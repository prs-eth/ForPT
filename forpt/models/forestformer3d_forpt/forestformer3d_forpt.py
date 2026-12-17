"""ForestFormer3D-ForPT: tree instance and semantic segmentation.

This is our adaptation of ForestFormer3D (Xiang et al., "ForestFormer3D: A
Unified Framework for End-to-End Segmentation of Forest LiDAR 3D Point
Clouds", ICCV 2025, https://github.com/SmartForest-no/ForestFormer3D) for the
instance segmentation experiments of the ForPT paper (Yue et al., "Toward a
Foundation Model for Forest Point Clouds", arXiv:2609.24787). Compared to the
original:

* the Sparse U-Net backbone is replaced by LitePT, so that the ForPT
  self-supervised weights can be transferred (fine-tuning, decoder probing
  with a frozen encoder, and head probing with a frozen encoder whose
  multi-scale features are concatenated);
* the full model is trained end-to-end from the start: with LitePT this
  performs better than the original two-stage training (the two MLP heads
  first, then the full model), and it is simpler;
* the two large training plots (BlueCat and Yuchen) are cut into tiles
  beforehand, for faster data sampling (tools/preprocess_forinstancev2_ins.py);
* the model is re-implemented natively in ForPT (no mmdet3d / mmengine /
  MinkowskiEngine).

The model voxelizes a cylindrical crop, runs a point backbone (LitePT here),
and predicts per-voxel embeddings and a binary tree/non-tree label. Instance
queries are sampled with farthest point sampling in embedding space among
the tree voxels; a transformer decoder turns them, together with one learned
query per semantic class, into instance and semantic masks. As in
ForestFormer3D, whole plots are segmented with overlapping cylinders whose
predictions are merged by confidence (``ForestFormer3DForPT.inference``).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import fps

from forpt.models.builder import MODELS, build_model
from forpt.models.utils.structure import Point
from .criterion import Criterion, discriminative_loss
from .query_decoder import QueryDecoder
from .utils import (
    cylinder_centers,
    grid_sample_mean,
    majority_instance_per_voxel,
    mask_matrix_nms,
    merge_instances_by_score,
    voxel_instance_masks,
    voxel_semantic_masks,
    voxelize,
)


def _head(in_channels, hidden_channels, out_channels):
    return [
        nn.Linear(in_channels, hidden_channels, bias=False),
        nn.BatchNorm1d(hidden_channels),
        nn.LeakyReLU(0.2),
        nn.Linear(hidden_channels, out_channels),
    ]


@MODELS.register_module("ForestFormer3D-ForPT")
class ForestFormer3DForPT(nn.Module):
    """
    Args:
        backbone (dict): backbone config; it must return per-voxel features
            (or a ``Point`` whose pooling hierarchy is concatenated back to
            the input voxels, as for LitePT with ``enc_mode=True``).
        backbone_out_channels (int): channels of the backbone features.
        head_channels (int): hidden width of the embedding and binary
            semantic heads.
        embed_channels (int): dimension of the query-sampling embedding.
        num_classes (int): number of semantic classes (0 is ground).
        voxel_size (float): voxel size of the network input.
        num_queries (int): number of instance queries sampled per crop.
        decoder (dict): ``QueryDecoder`` arguments.
        criterion (dict): ``Criterion`` arguments.
        freeze_backbone (bool): train only the heads and the decoder.
        test_cfg (dict): inference settings, see ``inference``.
    """

    def __init__(
        self,
        backbone,
        backbone_out_channels=72,
        head_channels=32,
        embed_channels=5,
        num_classes=3,
        voxel_size=0.2,
        num_queries=300,
        decoder=None,
        criterion=None,
        freeze_backbone=False,
        test_cfg=None,
    ):
        super().__init__()
        self.backbone = build_model(backbone)
        self.embed_head = nn.Sequential(
            *_head(backbone_out_channels, head_channels, embed_channels)
        )
        self.binary_sem_head = nn.Sequential(
            *_head(backbone_out_channels, head_channels, 2), nn.LogSoftmax(dim=-1)
        )
        decoder = dict(decoder or {})
        decoder.setdefault("in_channels", backbone_out_channels)
        decoder.setdefault("num_semantic_queries", num_classes)
        self.decoder = QueryDecoder(**decoder)
        criterion = dict(criterion or {})
        criterion.setdefault("num_semantic_classes", num_classes)
        self.criterion = Criterion(**criterion)
        self.num_classes = num_classes
        self.voxel_size = voxel_size
        self.num_queries = num_queries
        self.test_cfg = dict(
            radius=16.0,
            max_points=640000,
            topk_insts=300,
            inst_score_thr=0.0,
            npoint_thr=10,
            obj_normalization_thr=0.01,
            sp_score_thr=0.15,
            matrix_nms_kernel="linear",
            stuff_classes=[0],
            score_thr=0.4,
            edge_margin=0.5,
            merge_overlap_thr=0.3,
            min_instance_points=10,
            chunk=20000,
        )
        self.test_cfg.update(test_cfg or {})
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------------
    # shared
    # ------------------------------------------------------------------
    def extract_feat(self, coords):
        """Voxelize every cloud of a batch and run the backbone.

        Args:
            coords (list[Tensor]): point coordinates (N_i, 3) per sample.

        Returns:
            feats (list[Tensor]): voxel features (V_i, C) per sample.
            inverses (list[Tensor]): voxel index of every point per sample.
        """
        grid_coords, feats, inverses, batch = [], [], [], []
        for i, coord in enumerate(coords):
            grid_coord, feat, inverse = voxelize(coord, self.voxel_size)
            grid_coords.append(grid_coord)
            feats.append(feat)
            inverses.append(inverse)
            batch.append(
                torch.full((len(grid_coord),), i, dtype=torch.long, device=coord.device)
            )
        grid_coord = torch.cat(grid_coords)
        point = Point(
            feat=torch.cat(feats),
            grid_coord=grid_coord,
            coord=grid_coord.float(),
            batch=torch.cat(batch),
        )
        point = self.backbone(point)
        if isinstance(point, Point):
            # Encoder-only backbone: concatenate the features of every
            # pooling level back onto the input voxels.
            while "pooling_parent" in point.keys():
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            feat = point.feat
        else:
            feat = point
        feats = list(torch.split(feat, [len(g) for g in grid_coords]))
        return feats, inverses

    def sample_queries(self, embed, binary_logits):
        """Farthest point sampling in embedding space among tree voxels."""
        tree = torch.where(binary_logits.argmax(1) == 1)[0]
        if tree.numel() == 0:
            return tree
        ratio = min(self.num_queries / tree.numel(), 1.0)
        batch = torch.zeros(tree.numel(), dtype=torch.long, device=embed.device)
        return tree[fps(embed[tree].float(), batch, ratio=ratio)]

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def forward(self, input_dict):
        offset = input_dict["offset"].tolist()
        starts = [0] + offset[:-1]
        coords, segments, instances, ratios = [], [], [], []
        for s, e in zip(starts, offset):
            coords.append(input_dict["coord"][s:e])
            segments.append(input_dict["segment"][s:e].long())
            instances.append(input_dict["instance"][s:e].long())
            ratios.append(input_dict["instance_ratio"][s:e])
        feats, inverses = self.extract_feat(coords)
        embeds = [self.embed_head(x) for x in feats]
        binary_logits = [self.binary_sem_head(x) for x in feats]
        batch_size = len(feats)

        disc_loss, bi_loss = 0, 0
        for i in range(batch_size):
            foreground = instances[i] >= 0
            fg_voxels = torch.unique(inverses[i][foreground])
            fg_labels = majority_instance_per_voxel(
                instances[i][foreground], inverses[i][foreground]
            )
            disc_loss = disc_loss + discriminative_loss(embeds[i][fg_voxels], fg_labels)
            num_voxels = len(feats[i])
            fg_count = torch.zeros(num_voxels, device=feats[i].device)
            fg_count.index_add_(0, inverses[i], foreground.float())
            count = torch.bincount(inverses[i], minlength=num_voxels).float()
            bi_target = (fg_count / count > 0.5).long()
            bi_loss = bi_loss + F.nll_loss(binary_logits[i], bi_target)
        losses = dict(disc_loss=disc_loss / batch_size, bi_sem_loss=bi_loss / batch_size)

        dec_feats, queries, targets = [], [], []
        for i in range(batch_size):
            with torch.no_grad():
                foreground = instances[i] >= 0
                if torch.unique(inverses[i][foreground]).numel() < 10:
                    continue
                selected = self.sample_queries(embeds[i], binary_logits[i])
                if selected.numel() == 0:
                    continue
                voxel_instance = majority_instance_per_voxel(instances[i], inverses[i])
                inst_masks = voxel_instance_masks(instances[i], inverses[i])
                inst_ratio = torch.zeros(len(inst_masks), device=feats[i].device)
                inst_ratio[instances[i][foreground]] = ratios[i][foreground]
                targets.append(
                    dict(
                        sem_masks=voxel_semantic_masks(
                            segments[i], inverses[i], self.num_classes
                        ),
                        inst_masks=inst_masks,
                        inst_ratio=inst_ratio,
                        query_gt_ids=voxel_instance[selected],
                    )
                )
            dec_feats.append(feats[i])
            queries.append(feats[i][selected].detach())

        if len(dec_feats) > 0:
            out = self.decoder(dec_feats, queries)
            loss = self.criterion(out, targets)
            losses["inst_loss"] = loss.pop("inst_loss")
            losses["sem_loss"] = sum(loss.values())
        else:
            zero = sum(p.sum() * 0 for p in self.decoder.parameters())
            losses["inst_loss"] = zero
            losses["sem_loss"] = zero
        losses["loss"] = sum(losses.values())
        return losses

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def _predict_crop(self, coord):
        """Segment one crop (at most ``max_points`` points).

        Returns:
            semantic (N,) long: semantic label of every point.
            masks (K, N) bool, scores (K,): candidate tree instances.
        """
        cfg = self.test_cfg
        feats, inverses = self.extract_feat([coord])
        x, inverse = feats[0], inverses[0]
        embed = self.embed_head(x)
        binary_logits = self.binary_sem_head(x)
        tree = torch.where(binary_logits.argmax(1) == 1)[0]
        if tree.numel() <= 1:
            empty = torch.zeros(0, len(coord), dtype=torch.bool, device=coord.device)
            return binary_logits.argmax(1)[inverse], empty, coord.new_zeros(0)

        selected = self.sample_queries(embed, binary_logits)
        out = self.decoder([x], [x[selected]])
        n = self.num_classes
        pred_masks, pred_scores = out["masks"][0], out["scores"][0]

        semantic = pred_masks[-n:].sigmoid()[:, inverse].argmax(0)
        ground = coord[semantic == 0]
        ground_z_max = ground[:, 2].max().item() if len(ground) else float("inf")

        num_queries = len(selected)
        scores, topk = pred_scores[:-n].flatten().topk(
            min(cfg["topk_insts"], num_queries), sorted=False
        )
        masks = pred_masks[:-n][topk].sigmoid()
        mask_thr = masks > cfg["obj_normalization_thr"]
        scores = scores * (masks * mask_thr).sum(1) / (mask_thr.sum(1) + 1e-6)
        labels = torch.zeros_like(topk)
        scores, _, masks, _ = mask_matrix_nms(
            masks, labels, scores, kernel=cfg["matrix_nms_kernel"]
        )
        masks = (masks > cfg["sp_score_thr"])[:, inverse]

        # Masks mostly on stuff, or floating far above the ground, are dropped.
        stuff = torch.isin(semantic, torch.tensor(cfg["stuff_classes"], device=coord.device))
        num_mask_points = masks.sum(1)
        scores[(masks & stuff).sum(1) > num_mask_points / 2] = 0
        scores[num_mask_points == 0] = 0
        for i in torch.where(num_mask_points > 0)[0].tolist():
            if coord[masks[i], 2].min().item() > ground_z_max + 5:
                scores[i] = 0
        keep = (scores > cfg["inst_score_thr"]) & (num_mask_points > cfg["npoint_thr"])
        return semantic, masks[keep], scores[keep]

    @torch.no_grad()
    def inference(self, coord, step):
        """Segment a whole plot with overlapping cylinders.

        Args:
            coord (Tensor): (N, 3) point coordinates of the plot.
            step (float): distance between neighbouring cylinder centres.

        Returns:
            dict with ``semantic`` (N,) (-1 where no cylinder voted),
            ``instance`` (N,) (-1 for non-tree points), ``instance_scores``
            (K,) and ``point_scores`` (N,) as numpy arrays.
        """
        cfg = self.test_cfg
        radius = cfg["radius"]
        num_points = len(coord)
        device = coord.device
        votes = torch.zeros(num_points, self.num_classes, dtype=torch.int32, device=device)
        instance = np.full(num_points, -1, dtype=np.int64)
        point_score = np.zeros(num_points, dtype=float)
        candidates = []
        num_instances = 0

        for cx, cy in cylinder_centers(coord, step):
            in_cylinder = (coord[:, 0] - cx) ** 2 + (coord[:, 1] - cy) ** 2 <= radius**2
            pc1_index = torch.where(in_cylinder)[0]
            if len(pc1_index) == 0:
                continue
            pc1 = coord[pc1_index]
            pc2, _, pc1_to_pc2 = grid_sample_mean(pc1, pc1_index, self.voxel_size)
            if len(pc2) <= cfg["max_points"]:
                pc3, pc1_to_pc3 = pc2, pc1_to_pc2
            else:
                choice = torch.from_numpy(
                    np.random.choice(len(pc2), cfg["max_points"], replace=False)
                ).to(device)
                pc3 = pc2[choice]
                pc2_to_pc3 = torch.cat(
                    [
                        torch.cdist(pc2[s : s + cfg["chunk"]], pc3).argmin(1)
                        for s in range(0, len(pc2), cfg["chunk"])
                    ]
                )
                pc1_to_pc3 = pc2_to_pc3[pc1_to_pc2]

            semantic, masks, scores = self._predict_crop(pc3)
            votes.index_put_(
                (pc1_index, semantic[pc1_to_pc3]),
                torch.ones_like(pc1_index, dtype=torch.int32),
                accumulate=True,
            )

            # Keep confident instances that do not touch the cylinder border.
            dist = torch.sqrt((pc3[:, 0] - cx) ** 2 + (pc3[:, 1] - cy) ** 2)
            near_edge = dist > radius - cfg["edge_margin"]
            keep = (scores > cfg["score_thr"]) & ~(masks & near_edge).any(1)
            if not keep.any():
                continue
            masks, scores = masks[keep], scores[keep]

            # Every point of the cylinder takes its best-scoring instance; it
            # is written to the plot if better than what it already has.
            # (chunked: nonzero() is limited to 2^31 elements)
            chunk = max(1, torch.iinfo(torch.int32).max // len(masks) - 1_000_000)
            rows, cols = [], []
            for s in range(0, len(pc1), chunk):
                r, c = masks[:, pc1_to_pc3[s : s + chunk]].nonzero(as_tuple=True)
                rows.append(r)
                cols.append(c + s)
            rows, cols = torch.cat(rows), torch.cat(cols)
            hit_score = scores[rows]
            best_score = torch.full((len(pc1),), -1.0, device=device)
            best_score.index_reduce_(0, cols, hit_score, reduce="amax")
            best_mask = torch.full((len(pc1),), -1, dtype=torch.long, device=device)
            is_best = hit_score == best_score[cols]
            best_mask[cols[is_best]] = rows[is_best]

            pc1_index_np = pc1_index.cpu().numpy()
            best_score = best_score.cpu().numpy()
            best_mask = best_mask.cpu().numpy()
            better = best_score > point_score[pc1_index_np]
            if better.any():
                point_score[pc1_index_np[better]] = best_score[better]
                instance[pc1_index_np[better]] = num_instances + best_mask[better]
                rows_np, cols_np = rows.cpu().numpy(), cols.cpu().numpy()
                scores_np = scores.cpu().numpy()
                for m in np.unique(best_mask[better]):
                    candidates.append(
                        (
                            pc1_index_np[cols_np[rows_np == m]],
                            num_instances + int(m),
                            float(scores_np[m]),
                        )
                    )
            num_instances += len(masks)

        votes = votes.cpu().numpy()
        semantic = votes.argmax(1)
        semantic[votes.sum(1) == 0] = -1
        instance[semantic == 0] = -1

        valid = instance >= 0
        if valid.any():
            small = np.bincount(instance[valid]) < cfg["min_instance_points"]
            remove = valid.copy()
            remove[valid] = small[instance[valid]]
            instance[remove] = -1
        candidates = [c for c in candidates if np.any(instance[c[0]] == c[1])]
        instance, point_score = merge_instances_by_score(
            num_points, candidates, cfg["merge_overlap_thr"]
        )

        ids = np.unique(instance)
        ids = ids[ids >= 0]
        lut = np.full(ids.max() + 1 if len(ids) else 1, -1, dtype=np.int64)
        lut[ids] = np.arange(len(ids))
        instance[instance >= 0] = lut[instance[instance >= 0]]
        instance_scores = np.zeros(len(ids), dtype=float)
        if len(ids):
            _, first = np.unique(instance, return_index=True)
            first = first[-len(ids):]
            instance_scores = point_score[first]
        return dict(
            semantic=semantic,
            instance=instance,
            instance_scores=instance_scores,
            point_scores=point_score,
        )
