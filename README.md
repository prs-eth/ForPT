<div align="center">
<h1>Toward A Foundation Model for Forest Point Clouds</h1>

[**Yuanwen&nbsp;Yue**](https://ywyue.github.io/), [**Stefano&nbsp;Puliti**](https://scholar.google.com/citations?user=mrysxWoAAAAJ)<sup>†</sup>, [**Damien&nbsp;Robert**](https://drprojects.github.io/)<sup>†</sup>, [**Atakan&nbsp;Topaloğlu**](https://atakan-topaloglu.github.io/), [**Binbin&nbsp;Xiang**](https://scholar.google.com/citations?user=12YyiiIAAAAJ), [**Maciej&nbsp;Wielgosz**](https://scholar.google.com/citations?user=j563WT8AAAAJ), [**Jan&nbsp;Dirk&nbsp;Wegner**](https://scholar.google.com/citations?user=sxLG1rgAAAAJ&hl=en), [**Rasmus&nbsp;Astrup**](https://scholar.google.com/citations?user=8agrzhcAAAAJ), [**Christian&nbsp;Rupprecht**](https://chrirupp.github.io/),
[**Konrad&nbsp;Schindler**](https://scholar.google.com/citations?user=FZuNgqIAAAAJ&hl=en)

ETH&nbsp;Zurich,
University&nbsp;of&nbsp;Oxford,
Norwegian&nbsp;Institute&nbsp;of&nbsp;Bioeconomy&nbsp;Research&nbsp;(NIBIO),
University&nbsp;of&nbsp;Zurich

<sup>†</sup>Equal contribution

<a href="https://arxiv.org/abs/2609.24787"><img src="https://img.shields.io/badge/arXiv-ForPT-red" alt="Paper PDF"></a>
<a href="https://prs-eth.github.io/ForPT"><img src="https://img.shields.io/badge/Project_Page-ForPT-green" alt="Project Page"></a>
<a href='https://huggingface.co/spaces/prs-eth/ForPT'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-yellow' alt="HF Demo"></a>
<a href='https://huggingface.co/prs-eth/ForPT'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue' alt="HF Model"></a>

<img
  src="assets/pca.png"
  alt="teaser"
  width="800"
/>

</div>

**ForPT** is a self-supervised pretrained point cloud model for forests. We pretrain a [LitePT](https://github.com/prs-eth/LitePT) backbone on a large corpus of unlabeled airborne (ALS), UAV (ULS) and mobile (MLS) laser scans covering diverse forest ecosystems, and evaluate it on four forestry tasks: semantic segmentation, instance segmentation, tree species classification and tree age regression. Self-supervised pretraining accelerates convergence, improves performance when annotations are scarce, and transfers better than task-specific supervised pretraining.

## Environment
ForPT relies on [LitePT](https://github.com/prs-eth/LitePT). Follow the [instructions in the LitePT repository](https://github.com/prs-eth/LitePT#environment) to install the environment for LitePT. This is all you need to use the pretrained model. We recommend installing flash-attention and the PointROPE CUDA extension as in the LitePT instructions, for faster training and inference. Where they are not available, e.g. on GPUs older than Ampere such as the T4 of free Google Colab, ForPT falls back to plain PyTorch implementations with the same results. [Training](#training) needs a few more packages.

## Getting Started
To try ForPT without installing anything, use our [Hugging Face demo](https://huggingface.co/spaces/prs-eth/ForPT): pick an example or upload your own point cloud, and explore the pretrained features and try the fine-tuned models in your browser.

### Pretrained backbone (via PyTorch Hub)
Load the pretrained ForPT encoder in one line and turn any forest point cloud into per-point features, e.g. for clustering, retrieval, or as input to your own model. The weights are downloaded from [Hugging Face](https://huggingface.co/prs-eth/ForPT) on first use. This requires the environment above and a CUDA GPU:
```python
import numpy as np
import torch

xyz = np.load("your_point_cloud.npy")[:, :3]  # (N, 3) array of x, y, z in metres: a plot or a single tree

model = torch.hub.load("prs-eth/ForPT", "forpt")
feat = model(xyz)                             # (N, 1008) tensor: one feature per input point
```
The features concatenate all encoder stages, unpooled to the 5 cm input voxels. The encoder itself is `model.encoder`. From a local clone, use `torch.hub.load("path/to/ForPT", "forpt", source="local")`.

The notebook [`01_pretrained_backbone.ipynb`](notebooks/01_pretrained_backbone.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prs-eth/ForPT/blob/main/notebooks/01_pretrained_backbone.ipynb) explores the features on a forest plot and on single trees: PCA, KNN semantic segmentation and KNN species classification without training, and a similarity map that shows how the features match the same tree parts across trees (click a point to query it).

### Fine-tuned models (via PyTorch Hub)
The ForPT-finetune models of the [Model Zoo](#model-zoo) load the same way and take raw points, with the preprocessing of their test configs built in:
```python
plot_xyz = np.load("your_plot.npy")[:, :3]  # (N, 3) array of x, y, z in metres: a forest plot
tree_xyz = np.load("your_tree.npy")[:, :3]  # (M, 3) array of x, y, z in metres: a single tree

# Semantic segmentation of a plot
semseg = torch.hub.load("prs-eth/ForPT", "forpt_semseg")
labels = semseg(plot_xyz)          # (N,) 0 ground, 1 wood, 2 leaf

# Tree instance and semantic segmentation of a plot
insseg = torch.hub.load("prs-eth/ForPT", "forpt_insseg")
out = insseg(plot_xyz)             # out["instance"]: (N,) tree id per point, -1 for non-tree points
                                   # out["semantic"]: (N,) 0 ground, 1 wood, 2 leaf

# Species classification of a single tree (33 classes, as in FOR-species20K)
species = torch.hub.load("prs-eth/ForPT", "forpt_species")
prob = species(tree_xyz)           # (33,) probabilities over species.classes

# Age regression of a single tree (Norway spruce or Scots pine, as in FOR-age)
age = torch.hub.load("prs-eth/ForPT", "forpt_age")
years = age(tree_xyz)              # predicted age in years
```
The notebook [`02_finetuned_models.ipynb`](notebooks/02_finetuned_models.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prs-eth/ForPT/blob/main/notebooks/02_finetuned_models.ipynb) chains these models on a forest plot: it segments the trees, then predicts the species of every tree and the age of every spruce and pine.

## Data
All data should be placed in `ForPT/data`, organized as expected by the configs:

```
ForPT/data/
├── forinstancev2_sem/             # FOR-instanceV2 (semantic segmentation)
│   ├── train/ val/ test/
│   └── train_{5,10,20,50}.txt     # label-efficient training subsets
├── forinstancev2_ins/             # FOR-instanceV2 (instance segmentation)
│   ├── train/ val/ test/          # <scene>/{coord,segment,instance}.npy
│   └── train_{5,10,20,50}.txt     # label-efficient training subsets
├── forspecies20k/                 # FOR-species20K (species classification)
│   ├── processed/                 # full-resolution trees: <species>/<tree>.txt (x,y,z), test/, train/val/test splits
│   └── processed_8192/            # same trees downsampled to 8,192 points, plus train_{1,5,10,20,50}p.txt subsets
└── forage/                        # tree age regression
    ├── FORage_tree_metadata_train_val.csv  # official FOR-age train/val metadata
    ├── FORage_tree_metadata_test.csv       # hidden test set: sampleID, file (no age)
    ├── pc/<name>/coord.npy        # one point cloud per tree (test: <name> = sampleID)
    ├── forage_{train,val,test}_8192points_uniform.pth  # cached 8,192-point samples
    └── train_{5,10,20,50}p.txt    # label-efficient training subsets
```

We provide the preprocessed datasets on Hugging Face. To process the data yourself from the original releases instead, see [data_processing.md](data_processing.md).

| Dataset | Task | Download | Local folder |
|:-|:-|:-:|:-|
| FOR-instanceV2 | Semantic segmentation | [prs-eth/forpt-forinstancev2-sem](https://huggingface.co/datasets/prs-eth/forpt-forinstancev2-sem) | `forinstancev2_sem` |
| | Instance segmentation | [prs-eth/forpt-forinstancev2-ins](https://huggingface.co/datasets/prs-eth/forpt-forinstancev2-ins) | `forinstancev2_ins` |
| FOR-species20K | Species classification | [prs-eth/forpt-forspecies20k](https://huggingface.co/datasets/prs-eth/forpt-forspecies20k) | `forspecies20k` |
| FOR-age | Age regression | [prs-eth/forpt-forage](https://huggingface.co/datasets/prs-eth/forpt-forage) | `forage` |

Point clouds are packed into `.tar` files, while split lists, metadata CSVs and the FOR-age `.pth` caches are stored as-is. To download everything and unpack it into the layout above, run the following from the `ForPT` root (requires `pip install -U huggingface_hub`):

```shell
mkdir -p data && cd data

# FOR-instanceV2, semantic segmentation (~14 GB): train.tar, val.tar, test.tar
hf download prs-eth/forpt-forinstancev2-sem --repo-type dataset --local-dir forinstancev2_sem
# FOR-instanceV2, instance segmentation (~3.3 GB): train.tar, val.tar, test.tar
hf download prs-eth/forpt-forinstancev2-ins --repo-type dataset --local-dir forinstancev2_ins
# FOR-species20K (~168 GB): one tar per species folder in processed/ and processed_8192/
hf download prs-eth/forpt-forspecies20k --repo-type dataset --local-dir forspecies20k
# FOR-age (~13 GB): pc.tar
hf download prs-eth/forpt-forage --repo-type dataset --local-dir forage

# Unpack every tar next to itself, then delete the archive
find forinstancev2_sem forinstancev2_ins forspecies20k forage -name "*.tar" | while read f; do
    tar -xf "$f" -C "$(dirname "$f")" && rm "$f"
done
rm -rf {forinstancev2_sem,forinstancev2_ins,forspecies20k,forage}/{.cache,.gitattributes}
```

FOR-species20K is the largest download. The full-resolution `processed/` folder is only used by the `*-allpts` configs. If you only need the 8,192-point version used by all other configs, add `--include "processed_8192/*"` to its download command. Interrupted downloads resume when you rerun the same command.

## Model Zoo

### Pretrained backbone
| Model | Params | Pretraining data | Config | Checkpoint |
|:-|:-:|:-:|:-:|:-:|
| ForPT (LitePT-S) | 12.4M | ForPT corpus | [link](configs/00_ssl_pretrain/pretrain-forpt.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/00_ssl_pretrain/pretrain-forpt/model/epoch_30.pth) |

### Downstream tasks (100% labels)
| Task | Benchmark | Model | Config | Checkpoint |
|:-|:-:|:-|:-:|:-:|
| Semantic segmentation | FOR-instanceV2 | LitePT-scratch | [link](configs/01_forinstancev2_sem/semseg-litepts-scratch-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/01_forinstancev2_sem/semseg-litepts-scratch-p100/model/model_best.pth) |
| | | ForPT-linear probing | [link](configs/01_forinstancev2_sem/semseg-forpt-lin-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/01_forinstancev2_sem/semseg-forpt-lin-p100/model/model_best.pth) |
| | | ForPT-decoder probing | [link](configs/01_forinstancev2_sem/semseg-forpt-dec-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/01_forinstancev2_sem/semseg-forpt-dec-p100/model/model_best.pth) |
| | | ForPT-finetune | [link](configs/01_forinstancev2_sem/semseg-forpt-ft-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/01_forinstancev2_sem/semseg-forpt-ft-p100/model/model_best.pth) |
| Instance segmentation | FOR-instanceV2 | LitePT-scratch | [link](configs/02_forinstancev2_ins/insseg-litepts-scratch-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/02_forinstancev2_ins/insseg-litepts-scratch-p100/model/model_last.pth) |
| | | ForPT-head probing | [link](configs/02_forinstancev2_ins/insseg-forpt-head-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/02_forinstancev2_ins/insseg-forpt-head-p100/model/model_last.pth) |
| | | ForPT-decoder probing | [link](configs/02_forinstancev2_ins/insseg-forpt-dec-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/02_forinstancev2_ins/insseg-forpt-dec-p100/model/model_last.pth) |
| | | ForPT-finetune | [link](configs/02_forinstancev2_ins/insseg-forpt-ft-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/02_forinstancev2_ins/insseg-forpt-ft-p100/model/model_last.pth) |
| Species classification | FOR-species20K | LitePT-scratch | [link](configs/03_forspecies20k/cls-litepts-scratch-allpts.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/03_forspecies20k/cls-litepts-scratch-allpts/model/model_last.pth) |
| | | ForPT-linear probing | [link](configs/03_forspecies20k/cls-forpt-lin-allpts.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/03_forspecies20k/cls-forpt-lin-allpts/model/model_last.pth) |
| | | ForPT-finetune | [link](configs/03_forspecies20k/cls-forpt-ft-allpts.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/03_forspecies20k/cls-forpt-ft-allpts/model/model_last.pth) |
| Age regression | FOR-age | LitePT-scratch | [link](configs/04_forage/age-litepts-scratch-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/04_forage/age-litepts-scratch-p100/model/model_best.pth) |
| | | ForPT-linear probing | [link](configs/04_forage/age-forpt-lin-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/04_forage/age-forpt-lin-p100/model/model_best.pth) |
| | | ForPT-finetune | [link](configs/04_forage/age-forpt-ft-p100.py) | [Download](https://huggingface.co/prs-eth/ForPT/resolve/main/04_forage/age-forpt-ft-p100/model/model_best.pth) |

All checkpoints are hosted on [prs-eth/ForPT](https://huggingface.co/prs-eth/ForPT) under the `<task>/<config name>/model/` layout. To download them into `ForPT/weights`, where the configs expect them (e.g. `weights/00_ssl_pretrain/pretrain-forpt/model/epoch_30.pth`), run from the `ForPT` root:

```shell
hf download prs-eth/ForPT --local-dir weights --exclude ".gitattributes" --exclude "README.md"
```

## Training

Training and testing need a few packages on top of the [environment](#environment):
```shell
pip install pandas matplotlib seaborn tqdm
```

Configs are grouped by task under `configs/`. The `-d` flag of `scripts/train.sh` selects the config folder, and experiments are saved to `exp/${FOLDER}/${EXP_NAME}_<time>`, where `<time>` is the start time of the run. To resume an interrupted run from its last checkpoint, pass its full name and `-r true`, e.g. `-n semseg-forpt-ft-p100_2026-01-01-12-00-00 -r true`.

Config names follow the pattern `{task}-{init}-{protocol}-{labels}`:
- **Initialization and protocol**
  - `litepts-scratch`: LitePT-S trained from scratch (supervised baseline)
  - `forpt-lin`: linear probing on frozen ForPT features
  - `forpt-head`: head probing on frozen ForPT features for instance segmentation (ForestFormer3D-ForPT head)
  - `forpt-dec`: initialize from ForPT, freeze the encoder and train the decoder
  - `forpt-ft`: initialize from ForPT and fine-tune the full model
  - `{sem,ins,species,age}-pretrain-lin`: linear probing on a backbone pretrained with supervision on another task
- **Labels**: `p001`, `p005`, `p010`, `p020`, `p050` and `p100` train on 1%–100% of the training labels. `allpts` (species only) trains on train+val at full point density.

### Self-supervised pretraining
We pretrain on 16 nodes with 4 GPUs each. On a SLURM cluster, launch the script once per node; the node rank and master address are read from SLURM:
```shell
srun --nodes=16 --ntasks-per-node=1 sh scripts/train.sh -g 4 -m 16 -d 00_ssl_pretrain -c pretrain-forpt -n pretrain-forpt
```
`batch_size` in the configs is the total across all GPUs, so running on fewer GPUs increases the batch per GPU.

The pretraining data is not released. To pretrain on your own unlabeled scans, set `data_root` in [`pretrain-forpt.py`](configs/00_ssl_pretrain/pretrain-forpt.py).

All downstream experiments use a single node with 4 GPUs.

### Semantic segmentation (FOR-instanceV2)
```shell
# LitePT-scratch
sh scripts/train.sh -g 4 -d 01_forinstancev2_sem -c semseg-litepts-scratch-p100 -n semseg-litepts-scratch-p100
# ForPT-linear probing
sh scripts/train.sh -g 4 -d 01_forinstancev2_sem -c semseg-forpt-lin-p100 -n semseg-forpt-lin-p100
# ForPT-decoder probing
sh scripts/train.sh -g 4 -d 01_forinstancev2_sem -c semseg-forpt-dec-p100 -n semseg-forpt-dec-p100
# ForPT-finetune
sh scripts/train.sh -g 4 -d 01_forinstancev2_sem -c semseg-forpt-ft-p100 -n semseg-forpt-ft-p100
```

### Instance segmentation (FOR-instanceV2)
We use ForestFormer3D-ForPT, our adapted version of [ForestFormer3D](https://github.com/SmartForest-no/ForestFormer3D) with a LitePT-S backbone, trained end-to-end in a single stage (see the header of [`forestformer3d_forpt.py`](forpt/models/forestformer3d_forpt/forestformer3d_forpt.py) for the differences to the original). Training runs on random 16 m-radius cylinders; validation and test segment whole plots with overlapping cylinders, and the test set is evaluated with the last checkpoint.
```shell
# LitePT-scratch
sh scripts/train.sh -g 4 -d 02_forinstancev2_ins -c insseg-litepts-scratch-p100 -n insseg-litepts-scratch-p100
# ForPT-head probing
sh scripts/train.sh -g 4 -d 02_forinstancev2_ins -c insseg-forpt-head-p100 -n insseg-forpt-head-p100
# ForPT-decoder probing
sh scripts/train.sh -g 4 -d 02_forinstancev2_ins -c insseg-forpt-dec-p100 -n insseg-forpt-dec-p100
# ForPT-finetune
sh scripts/train.sh -g 4 -d 02_forinstancev2_ins -c insseg-forpt-ft-p100 -n insseg-forpt-ft-p100
```

### Species classification (FOR-species20K)
```shell
# LitePT-scratch
sh scripts/train.sh -g 4 -d 03_forspecies20k -c cls-litepts-scratch-allpts -n cls-litepts-scratch-allpts
# ForPT-linear probing
sh scripts/train.sh -g 4 -d 03_forspecies20k -c cls-forpt-lin-allpts -n cls-forpt-lin-allpts
# ForPT-finetune
sh scripts/train.sh -g 4 -d 03_forspecies20k -c cls-forpt-ft-allpts -n cls-forpt-ft-allpts
```

### Age regression (FOR-age)
```shell
# LitePT-scratch
sh scripts/train.sh -g 4 -d 04_forage -c age-litepts-scratch-p100 -n age-litepts-scratch-p100
# ForPT-linear probing
sh scripts/train.sh -g 4 -d 04_forage -c age-forpt-lin-p100 -n age-forpt-lin-p100
# ForPT-finetune
sh scripts/train.sh -g 4 -d 04_forage -c age-forpt-ft-p100 -n age-forpt-ft-p100
```

To run another protocol or label fraction, change the config name, e.g. `-c semseg-forpt-lin-p010` for linear probing with 10% of the labels.


## Testing

`scripts/test.sh` evaluates a checkpoint on the test set. It takes the same `-d`, `-c` and `-n` flags as `scripts/train.sh`, and `-w` is the checkpoint path. Results are written to `exp/${FOLDER}/${EXP_NAME}_<time>/`, with the log in `test.log`. To test the released checkpoints, first download them into `weights/` (see [Model Zoo](#model-zoo)).

### Semantic segmentation (FOR-instanceV2)
```shell
# LitePT-scratch
sh scripts/test.sh -g 1 -d 01_forinstancev2_sem -c semseg-litepts-scratch-p100 -n semseg-litepts-scratch-p100-test -w weights/01_forinstancev2_sem/semseg-litepts-scratch-p100/model/model_best.pth
# ForPT-linear probing
sh scripts/test.sh -g 1 -d 01_forinstancev2_sem -c semseg-forpt-lin-p100 -n semseg-forpt-lin-p100-test -w weights/01_forinstancev2_sem/semseg-forpt-lin-p100/model/model_best.pth
# ForPT-decoder probing
sh scripts/test.sh -g 1 -d 01_forinstancev2_sem -c semseg-forpt-dec-p100 -n semseg-forpt-dec-p100-test -w weights/01_forinstancev2_sem/semseg-forpt-dec-p100/model/model_best.pth
# ForPT-finetune
sh scripts/test.sh -g 1 -d 01_forinstancev2_sem -c semseg-forpt-ft-p100 -n semseg-forpt-ft-p100-test -w weights/01_forinstancev2_sem/semseg-forpt-ft-p100/model/model_best.pth
```

### Instance segmentation (FOR-instanceV2)
```shell
# LitePT-scratch
sh scripts/test.sh -g 1 -d 02_forinstancev2_ins -c insseg-litepts-scratch-p100 -n insseg-litepts-scratch-p100-test -w weights/02_forinstancev2_ins/insseg-litepts-scratch-p100/model/model_last.pth
# ForPT-head probing
sh scripts/test.sh -g 1 -d 02_forinstancev2_ins -c insseg-forpt-head-p100 -n insseg-forpt-head-p100-test -w weights/02_forinstancev2_ins/insseg-forpt-head-p100/model/model_last.pth
# ForPT-decoder probing
sh scripts/test.sh -g 1 -d 02_forinstancev2_ins -c insseg-forpt-dec-p100 -n insseg-forpt-dec-p100-test -w weights/02_forinstancev2_ins/insseg-forpt-dec-p100/model/model_last.pth
# ForPT-finetune
sh scripts/test.sh -g 1 -d 02_forinstancev2_ins -c insseg-forpt-ft-p100 -n insseg-forpt-ft-p100-test -w weights/02_forinstancev2_ins/insseg-forpt-ft-p100/model/model_last.pth
```
Each of the 29 test plots is segmented whole, with overlapping 16 m-radius cylinders, which takes about 6 minutes on one GPU. The metrics over all plots (semantic IoU per class and mIoU; instance coverage, precision, recall, F1, mAP25, mAP50 and mAP) and per plot are written to `evaluation_test.txt`. The predictions are saved per plot as `result/<plot>.ply`, with the predicted semantic class, tree instance and instance score of every point, next to the ground truth.

### Species classification (FOR-species20K)
```shell
# LitePT-scratch
sh scripts/test.sh -g 1 -d 03_forspecies20k -c cls-litepts-scratch-allpts -n cls-litepts-scratch-allpts-test -w weights/03_forspecies20k/cls-litepts-scratch-allpts/model/model_last.pth
# ForPT-linear probing
sh scripts/test.sh -g 1 -d 03_forspecies20k -c cls-forpt-lin-allpts -n cls-forpt-lin-allpts-test -w weights/03_forspecies20k/cls-forpt-lin-allpts/model/model_last.pth
# ForPT-finetune
sh scripts/test.sh -g 1 -d 03_forspecies20k -c cls-forpt-ft-allpts -n cls-forpt-ft-allpts-test -w weights/03_forspecies20k/cls-forpt-ft-allpts/model/model_last.pth
```
The test labels of FOR-species20K are not public, so no metrics are computed. The predicted species of the 2,255 test trees are written to `result/predictions_test.csv` (columns `treeID,predicted_species`), together with a zipped copy, `result/predictions_test.zip`.

### Age regression (FOR-age)
```shell
# LitePT-scratch
sh scripts/test.sh -g 1 -d 04_forage -c age-litepts-scratch-p100 -n age-litepts-scratch-p100-test -w weights/04_forage/age-litepts-scratch-p100/model/model_best.pth
# ForPT-linear probing
sh scripts/test.sh -g 1 -d 04_forage -c age-forpt-lin-p100 -n age-forpt-lin-p100-test -w weights/04_forage/age-forpt-lin-p100/model/model_best.pth
# ForPT-finetune
sh scripts/test.sh -g 1 -d 04_forage -c age-forpt-ft-p100 -n age-forpt-ft-p100-test -w weights/04_forage/age-forpt-ft-p100/model/model_best.pth
```
The test ages of FOR-age are hidden, so no metrics are computed. The predicted ages of the 254 test trees are written to `result/predictions_test.csv` (columns `sampleID,age_pred`), together with `result/predictions_test.zip`, which can be submitted to the FOR-age benchmark on Codabench for scoring.

## Citation

If you find this repository useful, please consider giving a star ⭐ and citing:
```
@article{yue2026forpt,
    title={Toward a foundation model for forest point clouds},
    author={Yue, Yuanwen and Puliti, Stefano and Robert, Damien and Topalo{\u{g}}lu, Atakan and Xiang, Binbin and Wielgosz, Maciej and Wegner, Jan Dirk and Astrup, Rasmus and Rupprecht, Christian and Schindler, Konrad},
    journal={arXiv preprint arXiv:2609.24787},
    year={2026}
}
```
```
@inproceedings{yuelitept2026,
    title={{LitePT: Lighter Yet Stronger Point Transformer}},
    author={Yue, Yuanwen and Robert, Damien and Wang, Jianyuan and Hong, Sunghwan and Wegner, Jan Dirk and Rupprecht, Christian and Schindler, Konrad},
    booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2026}
}
```

## Acknowledgment
Parts of our code are adapted from [LitePT](https://github.com/prs-eth/LitePT), [Pointcept](https://github.com/Pointcept/Pointcept), [Sonata](https://github.com/facebookresearch/sonata), [ForestFormer3D](https://github.com/SmartForest-no/ForestFormer3D), and [FOR-age](https://github.com/SingleTree-EU/FORage). We thank the authors for making their code publicly available.
Part of the compute is supported by the Swiss AI Initiative under projects a0182 and a144 on the Alps supercomputer. 

The project is supported by the Circular Bio-based Europe Joint Undertaking (CBE JU) and its members under Grant Agreement No 101157488 (SingleTree). This project is also funded by the EU Horizon Europe program under Grant Agreement No 101213369 (DVPS) and Grant Agreement No 101131841 (Embed2Scale). Additional funding for Embed2Scale has been provided by the Swiss State Secretariat for Education, Research and Innovation (SERI) and UK Research and Innovation (UKRI).

Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or CBE JU. Neither the European Union nor the CBE JU can be held responsible for them.

<p align="center">
  <img src="assets/singletree_logo.svg" align="middle" alt="SingleTree" height="52">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/CBE_JU_logo_colour.png" align="middle" alt="Circular Bio-based Europe Joint Undertaking" height="60">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/biobased_industries_logo_colour.png" align="middle" alt="Bio-based Industries Consortium" height="30">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/Co-fundedbytheEU_logo_colour.png" align="middle" alt="Co-funded by the European Union" height="30">
</p>
