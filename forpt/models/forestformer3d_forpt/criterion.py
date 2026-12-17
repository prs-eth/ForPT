"""Losses of ForestFormer3D.

* ``discriminative_loss``: pull/push loss on the voxel embeddings that are
  used to sample the instance queries.
* ``InstanceCriterion``: one-to-many matching (every query is supervised by
  the ground-truth tree its seed voxel belongs to) with mask BCE, mask dice
  and an IoU-regression score loss, on the last and every auxiliary layer.
* ``SemanticCriterion``: sigmoid BCE between the semantic queries' masks and
  the one-hot voxel labels, on the last and every auxiliary layer.
"""

import torch
import torch.nn.functional as F
from torch_scatter import scatter


def discriminative_loss(
    embedding,
    labels,
    delta_v=0.5,
    delta_d=1.5,
    param_var=1.0,
    param_dist=1.0,
    param_reg=0.001,
):
    """Discriminative loss (De Brabandere et al.) with L1 distances.

    Args:
        embedding (Tensor): (N, D) voxel embeddings of one sample.
        labels (Tensor): (N,) instance id of every voxel.
    """
    feature_dim = embedding.shape[1]
    _, unique_id, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    num_instances = counts.shape[0]
    if num_instances == 0:
        return embedding.sum() * 0
    mu = scatter(embedding, unique_id, dim=0, reduce="sum") / (counts[:, None] + 1e-8)

    distance = torch.norm(embedding - mu[unique_id], p=1, dim=1)
    distance = torch.clip(distance - delta_v, min=0.0).square()
    l_var = scatter(distance, unique_id, dim=0, reduce="sum") / (counts + 1e-8)
    l_var = l_var.sum() / num_instances

    if num_instances == 1:
        l_dist = embedding.new_zeros(())
    else:
        mu_diff = mu[:, None, :] - mu[None, :, :]
        off_diagonal = ~torch.eye(num_instances, dtype=torch.bool, device=mu.device)
        mu_norm = torch.norm(mu_diff[off_diagonal].reshape(-1, feature_dim), p=1, dim=1)
        l_dist = torch.clip(2.0 * delta_d - mu_norm, min=0.0).square().mean()

    l_reg = torch.norm(mu, p=1, dim=1).mean()
    return param_var * l_var + param_dist * l_dist + param_reg * l_reg


def dice_loss(inputs, targets):
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    return (1 - (numerator + 1) / (denominator + 1)).mean()


@torch.no_grad()
def iou_with_crop(inputs, targets, ratio):
    """IoU of predicted and target masks, where the target is only the part
    of a tree inside the crop: its full size is ``targets.sum() / ratio``."""
    inputs = (inputs.sigmoid() >= 0.5).to(inputs.dtype)
    targets = (targets > 0.5).to(targets.dtype)
    intersection = (inputs * targets).sum(-1)
    union = targets.sum(-1) / ratio + inputs.sum(-1) - intersection
    return intersection / (union + 1e-6)


class InstanceCriterion:
    """Mask BCE + dice + score loss with one-to-many query matching.

    Args:
        loss_weight (list[float]): weights of mask BCE, mask dice and score.
    """

    def __init__(self, loss_weight=(1.0, 1.0, 0.5)):
        self.loss_weight = loss_weight

    def _layer_loss(self, pred_masks, pred_scores, targets, last_layer):
        batch_size = len(pred_masks)
        score_losses, bce_losses, dice_losses = [], [], []
        for mask, score, target in zip(pred_masks, pred_scores, targets):
            if target["inst_masks"].shape[0] == 0:
                continue
            gt_ids = target["query_gt_ids"]
            matched = gt_ids != -1
            tgt_mask = torch.zeros_like(mask)
            tgt_mask[matched] = target["inst_masks"][gt_ids[matched]].to(mask.dtype)
            bce_losses.append(F.binary_cross_entropy_with_logits(mask, tgt_mask))
            dice_losses.append(dice_loss(mask, tgt_mask))

            tgt_score = torch.zeros_like(score)
            if matched.any():
                tgt_score[matched] = iou_with_crop(
                    mask[matched],
                    tgt_mask[matched],
                    target["inst_ratio"][gt_ids[matched]].to(mask.dtype),
                ).unsqueeze(1)
            score_losses.append(F.mse_loss(score, tgt_score))

        if len(bce_losses) == 0:
            return 0
        score_loss = torch.stack(score_losses).sum() / batch_size
        bce_loss = torch.stack(bce_losses).mean()
        dice_loss_ = torch.stack(dice_losses).sum() * 4 / len(dice_losses)
        if not last_layer:
            dice_loss_ = dice_loss_ / batch_size
        return (
            self.loss_weight[0] * bce_loss
            + self.loss_weight[1] * dice_loss_
            + self.loss_weight[2] * score_loss
        )

    def __call__(self, pred, targets):
        loss = self._layer_loss(pred["masks"], pred["scores"], targets, True)
        for aux in pred.get("aux_outputs", []):
            loss = loss + self._layer_loss(aux["masks"], aux["scores"], targets, False)
        return loss


class SemanticCriterion:
    """Sigmoid BCE of the semantic-query masks against one-hot voxel labels."""

    def __init__(self, loss_weight=2.0):
        self.loss_weight = loss_weight

    def _layer_loss(self, sem_masks, targets):
        losses = [
            F.binary_cross_entropy_with_logits(mask.T, target["sem_masks"].T)
            for mask, target in zip(sem_masks, targets)
        ]
        return self.loss_weight * torch.stack(losses).mean()

    def __call__(self, pred, targets):
        loss = dict(last_layer_seg_loss=self._layer_loss(pred["masks"], targets))
        for i, aux in enumerate(pred.get("aux_outputs", [])):
            loss[f"layer_{i}_seg_loss"] = self._layer_loss(aux["masks"], targets)
        return loss


class Criterion:
    """Split decoder outputs into instance and semantic queries and compute
    both losses.

    Args:
        num_semantic_classes (int): number of semantic queries, which are the
            last queries of the decoder output.
        sem_loss_weight (float): weight of the semantic loss.
        inst_loss_weight (list[float]): weights of mask BCE, dice and score.
    """

    def __init__(self, num_semantic_classes=3, sem_loss_weight=2.0, inst_loss_weight=(1.0, 1.0, 0.5)):
        self.num_semantic_classes = num_semantic_classes
        self.sem_criterion = SemanticCriterion(sem_loss_weight)
        self.inst_criterion = InstanceCriterion(inst_loss_weight)

    def _split(self, out):
        n = self.num_semantic_classes
        inst = dict(
            masks=[m[:-n] for m in out["masks"]],
            scores=[s[:-n] for s in out["scores"]],
        )
        sem = dict(masks=[m[-n:] for m in out["masks"]])
        return inst, sem

    def __call__(self, pred, targets):
        """
        Args:
            pred (dict): decoder output.
            targets (list[dict]): per sample ``sem_masks`` (C, V) one-hot,
                ``inst_masks`` (K, V) bool, ``inst_ratio`` (K,) fraction of
                every tree inside the crop and ``query_gt_ids`` (Q,) ground
                truth of every query (-1 for background queries).
        """
        inst_pred, sem_pred = self._split(pred)
        inst_pred["aux_outputs"], sem_pred["aux_outputs"] = [], []
        for aux in pred.get("aux_outputs", []):
            inst_aux, sem_aux = self._split(aux)
            inst_pred["aux_outputs"].append(inst_aux)
            sem_pred["aux_outputs"].append(sem_aux)
        loss = dict(inst_loss=self.inst_criterion(inst_pred, targets))
        loss.update(self.sem_criterion(sem_pred, targets))
        return loss
