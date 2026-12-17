_base_ = ["../_base_/default_runtime.py"]

# misc settings
batch_size = 8  # total batch size across all GPUs
num_worker = 48
mix_prob = 0
empty_cache = False
enable_amp = False
clip_grad = 10.0
find_unused_parameters = True

wandb_project = "ForPT-forinstancev2-ins"
save_path = "exp/02_forinstancev2_ins/insseg-forpt-ft-p050"
weight = "weights/00_ssl_pretrain/pretrain-forpt/model/epoch_30.pth"

# model settings
model = dict(
    type="ForestFormer3D-ForPT",
    backbone_out_channels=72,
    backbone=dict(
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
        dec_depths=(2, 2, 2, 2),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(True, True, True, False),
        dec_attn=(False, False, False, True),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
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
        enc_mode=False,
        freeze_encoder=False,
    ),
    head_channels=32,
    embed_channels=5,
    num_classes=3,
    voxel_size=0.2,
    num_queries=300,
    decoder=dict(
        num_layers=6,
        d_model=256,
        num_heads=8,
        hidden_dim=1024,
        dropout=0.0,
        activation_fn="gelu",
        iter_pred=True,
        attn_mask=True,
        fix_attention=True,
        objectness_flag=True,
    ),
    criterion=dict(sem_loss_weight=2.0, inst_loss_weight=(1.0, 1.0, 0.5)),
    freeze_backbone=False,
    test_cfg=dict(radius=16.0, max_points=640000, score_thr=0.4, merge_overlap_thr=0.3),
)

# scheduler settings
# 3000 epochs (passes over the training scenes): 15300 iterations on 4 GPUs.
# One trainer epoch is 10 passes; validation and checkpoints count trainer epochs.
epoch = 3000
eval_epoch = 300
optimizer = dict(type="AdamW", lr=0.0004, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=0.0004,
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)

# dataset settings
dataset_type = "ForInstanceV2InsDataset"
data_root = "data/forinstancev2_ins"

data = dict(
    num_classes=3,
    ignore_index=-1,
    names=["ground", "wood", "leaf"],
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        lr_file=f"{data_root}/train_50.txt",
        transform=[
            dict(type="InstanceCylinderCrop", radius=16.0, max_points=640000),
            dict(type="UniformJitter", half_range=0.1),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=1),
            dict(type="RandomScale", scale=[0.8, 1.2]),
            dict(type="RandomGaussianShift", std=[0.1, 0.1, 0.1]),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("coord", "segment", "instance", "instance_ratio")),
        ],
        test_mode=False,
    ),
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[dict(type="ToTensor")],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="test",
        data_root=data_root,
        transform=[dict(type="ToTensor")],
        test_mode=False,
    ),
)

# hooks
hooks = [
    dict(
        type="CheckpointLoaderList",
        keywords=[
            "module.student.backbone.embedding",
            "module.student.backbone.enc.enc0",
            "module.student.backbone.enc.enc1",
        ],
        replacement=[
            "module.backbone.embedding",
            "module.backbone.enc.enc0",
            "module.backbone.enc.enc1",
        ],
    ),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(
        type="InsSegEvaluator",
        val_interval=1,
        dynamic_intervals=[(5, 5), (50, 50)],
        step=8.0,
        metric="F1",
    ),
    dict(type="CheckpointSaver", save_freq=30),
    dict(type="PreciseEvaluator", test_last=True),
]

# trainer
train = dict(type="DefaultTrainer")

# tester
test = dict(type="InsSegTester", verbose=True, step=4.0, save_pred=True)
