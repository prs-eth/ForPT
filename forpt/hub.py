"""
ForPT for PyTorch Hub: the pretrained encoder and the fine-tuned models, each behind a single call
that takes raw points (an (N, 3) array of x, y, z in metres).

    model = torch.hub.load("prs-eth/ForPT", "forpt")
    feat = model(xyz)  # (N, 1008) features

    forpt_semseg, forpt_insseg: a plot -> per-point classes / tree instances (fine-tuned on FOR-instanceV2)
    forpt_species, forpt_age:   a single tree -> species probabilities / age
                                (fine-tuned on FOR-species20K / FOR-age)

See hubconf.py at the repository root.
"""

import os

import numpy as np
import torch
import torch.nn as nn

WEIGHTS_REPO = "prs-eth/ForPT"
WEIGHTS_FILE = "00_ssl_pretrain/pretrain-forpt/model/epoch_30.pth"
GRID_SIZE = 0.05  # voxel size of the encoder input (m), as in pretraining
FEAT_DIM = 1008   # 36 + 72 + 144 + 252 + 504: all encoder stages, concatenated

# LitePT-S encoder, as in configs/00_ssl_pretrain/pretrain-forpt.py
BACKBONE = dict(
    type="LitePT-v1m2",
    in_channels=3,
    order=("z", "z-trans", "hilbert", "hilbert-trans"),
    stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2),
    enc_channels=(36, 72, 144, 252, 504),
    enc_num_head=(2, 4, 8, 14, 28),
    enc_patch_size=(1024, 1024, 1024, 1024, 1024),
    enc_conv=(True, True, True, False, False),
    enc_attn=(False, False, False, True, True),
    enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
    mlp_ratio=4,
    qkv_bias=True,
    qk_scale=None,
    attn_drop=0.0,
    proj_drop=0.0,
    drop_path=0.3,
    shuffle_orders=True,
    pre_norm=True,
    traceable=False,
    mask_token=False,
    enc_mode=True,
    freeze_encoder=False,
)


class ForPT(nn.Module):
    """The ForPT encoder with its input preprocessing and output unpooling.

    forward(xyz) takes one point cloud, an (N, >=3) array or tensor whose first three columns are
    x, y, z in metres, and returns an (N, 1008) float tensor: the features of all encoder stages,
    unpooled to the input voxels and concatenated, one row per input point. Points in the same
    5 cm voxel share a feature. The encoder itself is `self.encoder`, e.g. to fine-tune it.
    """

    def __init__(self, encoder, grid_size=GRID_SIZE, amp=True):
        super().__init__()
        from forpt.datasets.transform import Compose

        self.encoder = encoder
        self.amp = amp
        self.transform = Compose([
            dict(type="CenterShift", apply_z=True),
            dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train",
                 return_grid_coord=True, return_inverse=True),
            dict(type="CenterShift", apply_z=False),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("coord", "grid_coord", "inverse"), feat_keys=("coord",)),
        ])

    @torch.no_grad()
    def forward(self, xyz):
        from forpt.models.utils.structure import Point

        if torch.is_tensor(xyz):
            xyz = xyz.detach().cpu().numpy()
        data = self.transform(dict(coord=np.asarray(xyz)[:, :3].astype(np.float32)))
        device = next(self.encoder.parameters()).device
        inp = {k: data[k].to(device) for k in ("coord", "grid_coord", "feat", "offset")}
        with torch.autocast(device.type, dtype=torch.float16, enabled=self.amp):
            point = self.encoder(Point(inp))
            # unpool every encoder stage back to the input voxels and concatenate
            while "pooling_parent" in point.keys():
                parent = point.pop("pooling_parent")
                parent.feat = torch.cat([parent.feat, point.feat[point.pop("pooling_inverse")]], dim=-1)
                point = parent
        return point.feat.float()[data["inverse"].to(device)]


def forpt(pretrained=True, weights=None, device="cuda", **kwargs):
    """ForPT (LitePT-S, 12.4M parameters) pretrained on forest point clouds.

    pretrained: load the ForPT weights (from the Hugging Face Hub, or from `weights`).
    weights: a local checkpoint path to load instead of downloading it.
    device: where to put the model; the encoder needs a CUDA GPU.
    kwargs: passed to ForPT, e.g. amp=False to run in float32.
    """
    from forpt.models import build_model

    encoder = build_model(dict(BACKBONE))
    if pretrained:
        if weights is None:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        prefix = "module.student.backbone."
        state = {k[len(prefix):]: v for k, v in state.items()
                 if k.startswith(prefix) and k != prefix + "embedding.mask_token"}  # pretraining only
        encoder.load_state_dict(state, strict=True)
    return ForPT(encoder, **kwargs).to(device).eval()


# ----------------------------------------------------------------------------- fine-tuned models
# ForPT-finetune of the model zoo (100 % of the labels); each runs as the test pipeline of its config
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = dict(
    semseg=("configs/01_forinstancev2_sem/semseg-forpt-ft-p100.py",
            "01_forinstancev2_sem/semseg-forpt-ft-p100/model/model_best.pth"),
    insseg=("configs/02_forinstancev2_ins/insseg-forpt-ft-p100.py",
            "02_forinstancev2_ins/insseg-forpt-ft-p100/model/model_last.pth"),
    species=("configs/03_forspecies20k/cls-forpt-ft-allpts.py",
             "03_forspecies20k/cls-forpt-ft-allpts/model/model_last.pth"),
    age=("configs/04_forage/age-forpt-ft-p100.py",
         "04_forage/age-forpt-ft-p100/model/model_best.pth"),
)
AGE_POINTS = 8192  # FOR-age trees are reduced to 8,192 points by farthest point sampling


def _to_numpy(xyz):
    if torch.is_tensor(xyz):
        xyz = xyz.detach().cpu().numpy()
    return np.asarray(xyz)[:, :3].astype(np.float64)


def _voxelize(xyz, grid_size=GRID_SIZE, center=True, inverse=False):
    """The test transform of the configs: (centring,) 5 cm voxels, coordinates as the input feature."""
    from forpt.datasets.transform import Compose

    keys = ("coord", "grid_coord", "inverse") if inverse else ("coord", "grid_coord")
    return Compose(
        ([dict(type="CenterShift", apply_z=True)] if center else [])
        + [dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train",
                return_grid_coord=True, return_inverse=inverse)]
        + ([dict(type="CenterShift", apply_z=False)] if center and inverse else [])
        + [dict(type="ToTensor"), dict(type="Collect", keys=keys, feat_keys=("coord",))]
    )(dict(coord=xyz.astype(np.float32)))


def _plot_local(xyz):
    """Plot coordinates near 0: centred in x and y, lowest point at z = 0."""
    return xyz - np.r_[(xyz[:, :2].min(0) + xyz[:, :2].max(0)) / 2, xyz[:, 2].min()]


def _tree_local(xyz):
    """As the preprocessing of FOR-species20K and FOR-age: the minimum of the tree at the origin."""
    return xyz - xyz.min(0)


class _TaskModel(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        self.model = model
        self.cfg = cfg

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _run(self, data):
        return self.model({k: data[k].to(self.device) for k in ("coord", "grid_coord", "feat", "offset")})


class ForPTSemSeg(_TaskModel):
    """Semantic segmentation of a plot: forward(xyz) -> (N,) labels, see `classes`."""

    classes = ("ground", "wood", "leaf")

    @torch.no_grad()
    def forward(self, xyz):
        data = _voxelize(_plot_local(_to_numpy(xyz)), inverse=True)
        return self._run(data)["seg_logits"].argmax(1)[data["inverse"].to(self.device)]


class ForPTInsSeg(_TaskModel):
    """Tree instance segmentation of a plot (ForestFormer3D-ForPT head).

    forward(xyz, step=4.0) -> dict with per point `semantic` (N,) labels (see `classes`) and
    `instance` (N,) tree ids (-1: not a tree), and `instance_scores` (K,) per tree. The plot is
    processed in cylinders of 16 m radius placed every `step` metres, each averaged into 0.2 m
    voxels (unlike the 5 cm voxels of the other models), as in the test pipeline of the config.
    """

    classes = ("ground", "wood", "leaf")

    @torch.no_grad()
    def forward(self, xyz, step=None):
        coord = torch.as_tensor(_plot_local(_to_numpy(xyz)), dtype=torch.float32, device=self.device)
        out = self.model.inference(coord, self.cfg.test.step if step is None else step)
        return dict(semantic=out["semantic"], instance=out["instance"], instance_scores=out["instance_scores"])


class ForPTSpecies(_TaskModel):
    """Tree species classification of one tree: forward(xyz) -> (C,) probabilities
    over `classes`."""

    @property
    def classes(self):
        return tuple(self.cfg.data.names)

    @torch.no_grad()
    def forward(self, xyz):
        return self._run(_voxelize(_tree_local(_to_numpy(xyz))))["cls_logits"].float().softmax(1)[0]


class ForPTAge(_TaskModel):
    """Tree age regression of one tree (Norway spruce and Scots pine): forward(xyz) -> age in years."""

    @torch.no_grad()
    def forward(self, xyz):
        from torch_cluster import fps

        local = _tree_local(_to_numpy(xyz))
        if len(local) > AGE_POINTS:  # as the FOR-age caches: farthest point sampling from the first point
            pts = torch.as_tensor(local, dtype=torch.float32, device=self.device)
            idx = fps(pts, ratio=AGE_POINTS / len(pts) + 1e-7, random_start=False)[:AGE_POINTS]
            local = local[idx.sort().values.cpu().numpy()]
        return float(self._run(_voxelize(local, center=False))["reg_logits"].reshape(-1)[0])


def _task_model(task, cls, pretrained=True, weights=None, device="cuda"):
    from forpt.models import build_model
    from forpt.utils.config import Config

    config, ckpt = TASKS[task]
    cfg = Config.fromfile(os.path.join(REPO_ROOT, config))
    if "criteria" in cfg.model:
        cfg.model.criteria = []  # the losses are not needed (and the age loss reads the training metadata)
    model = build_model(cfg.model)
    if pretrained:
        if weights is None:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(WEIGHTS_REPO, ckpt)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        state = {k[len("module."):] if k.startswith("module.") else k: v
                 for k, v in state.get("state_dict", state).items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not missing, f"{task}: missing weights {missing[:5]}"
        assert all("criteri" in k for k in unexpected), f"{task}: unexpected weights {unexpected[:5]}"
    return cls(model, cfg).to(device).eval()


def forpt_semseg(pretrained=True, weights=None, device="cuda"):
    """ForPT fine-tuned for semantic segmentation (ground, wood, leaf) on FOR-instanceV2."""
    return _task_model("semseg", ForPTSemSeg, pretrained, weights, device)


def forpt_insseg(pretrained=True, weights=None, device="cuda"):
    """ForPT fine-tuned for tree instance segmentation on FOR-instanceV2 (ForestFormer3D-ForPT)."""
    return _task_model("insseg", ForPTInsSeg, pretrained, weights, device)


def forpt_species(pretrained=True, weights=None, device="cuda"):
    """ForPT fine-tuned for tree species classification (33 species) on FOR-species20K."""
    return _task_model("species", ForPTSpecies, pretrained, weights, device)


def forpt_age(pretrained=True, weights=None, device="cuda"):
    """ForPT fine-tuned for tree age regression on FOR-age."""
    return _task_model("age", ForPTAge, pretrained, weights, device)
