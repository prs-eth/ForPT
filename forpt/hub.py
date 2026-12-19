"""
ForPT for PyTorch Hub: the pretrained encoder behind a single call that maps raw points to features.

    model = torch.hub.load("prs-eth/ForPT", "forpt")
    feat = model(xyz)  # (N, 3) points in metres -> (N, 1008) features

See hubconf.py at the repository root.
"""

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
