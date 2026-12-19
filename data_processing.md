# Data processing

This page explains how to build the datasets used by ForPT from their original releases. **You do not need it to use ForPT**: the preprocessed datasets can be downloaded directly from Hugging Face, see [Data](README.md#data) in the README.

All commands are run from the `ForPT` root. Every dataset is written to `data/`, in the layout shown in the README.

## FOR-instanceV2: semantic segmentation

1. Download `train_val_data.zip` and `test_data.zip` of the FOR-instanceV2 dataset from [Zenodo](https://zenodo.org/records/16742708) and unzip both into the same folder (the same raw data as for instance segmentation below).

2. Convert it:

    ```shell
    python tools/preprocess_forinstancev2_sem.py \
        --src <folder with train_val_data/ and test_data/> \
        --dst data/forinstancev2_sem \
        --workers 8
    ```

    `--workers` sets how many plots are processed in parallel. With 16 workers, it takes about 4 minutes.

The output is:

```
data/forinstancev2_sem/
├── train/<scene>/{coord,segment,instance}.npy
├── val/<scene>/...
├── test/<scene>/...
└── train_{5,10,20,50}.txt                        # label-efficient training subsets
```

`coord` holds the point coordinates. `segment` is the semantic label (0 ground, 1 wood, 2 leaf). `instance` is the tree id, renumbered from 1 (0 for ground).

- The two largest plots (`RN_merged_trees` and `dls_merged_230209_panoptic`) are rotated so that their main axis is aligned with x, and cut into 20 m × 20 m tiles, in all three splits. With the other plots, this gives 128 training, 40 validation and 45 test scenes.
- Every scene is shifted so that its minimum is at the origin. Points are kept at full resolution; grid sampling is done during training.
- Scene names drop the region prefix of the original file names, e.g. `CULS_CULS_plot_1_annotated_train` becomes `CULS_plot_1_annotated_train`.
- The 5 / 10 / 20 / 50 % subsets contain 6 / 12 / 25 / 64 of the 128 training scenes. Each subset contains the smaller ones.

The output matches our released files, up to float32 rounding (a few µm) in the coordinates of some rotated tiles.

## FOR-instanceV2: instance segmentation

1. Download `train_val_data.zip` and `test_data.zip` of the FOR-instanceV2 dataset from [Zenodo](https://zenodo.org/records/16742708) and unzip both into the same folder. It then contains `train_val_data/` (48 training and 17 validation plots) and `test_data/` (29 test plots), one `.ply` file per plot.

2. Convert it:

    ```shell
    python tools/preprocess_forinstancev2_ins.py \
        --src <folder with train_val_data/ and test_data/> \
        --dst data/forinstancev2_ins \
        --workers 8
    ```

    `--workers` sets how many plots are processed in parallel. With 16 workers, it takes about 3 minutes and 30 GB of memory.

The output is:

```
data/forinstancev2_ins/
├── train/<scene>/{coord,segment,instance}.npy
├── val/<scene>/...                               # 17 plots
├── test/<scene>/...                              # 29 plots
└── train_{5,10,20,50}.txt                        # label-efficient training subsets
```

`coord` holds the point coordinates. `segment` is the semantic label (0 ground, 1 wood, 2 leaf). `instance` is the tree id (0 for ground).


- Every plot is shifted by the mean of its x and y coordinates and the minimum of its z coordinate.
- The two largest training plots (`BlueCat_RN_merged_trees` and `Yuchen_2023_dls_merged_230209_panoptic`) are rotated so that their main axis is aligned with x, and cut into 32 m × 32 m tiles (24 and 13 tiles). With the other 46 training plots, this gives 83 training scenes.
- Training scenes are grid-sampled at 0.2 m, keeping one random point per cell. This is done once offline, so that training does not need to grid-sample on the fly and runs faster. Validation and test plots are kept whole at full resolution; the model segments them with overlapping cylinders.
- The 5 / 10 / 20 / 50 % subsets contain 4 / 8 / 16 / 41 of the 83 training scenes. Each subset contains the smaller ones.

The random point kept in each grid cell is seeded by the scene name, so repeated runs give the same files. They differ from our released files only in which point of a cell is kept.

## FOR-species20K: species classification

1. Download `dev.zip`, `test.zip` and `tree_metadata_dev.csv` of the FOR-species20K dataset from [Zenodo](https://zenodo.org/records/13255198) into one folder, and unzip `dev.zip` into `dev/` and `test.zip` into `test/`. They contain one `.laz` file per tree: 17,707 labelled trees in `dev/` and 2,255 test trees in `test/`.

2. Convert it. This needs `laspy` with a LAZ backend (`pip install "laspy[lazrs]"`) and a GPU:

    ```shell
    python tools/preprocess_forspecies20k.py \
        --src <folder with dev/, test/ and tree_metadata_dev.csv> \
        --dst data/forspecies20k \
        --workers 16
    ```

    `--workers` sets how many trees are read and written in parallel. Farthest point sampling runs on all visible GPUs. On one node with 4 GPUs and 128 workers, it takes about 2 hours. If the run is interrupted, run the same command again: trees that are already written are skipped.

The output is:

```
data/forspecies20k/
├── processed/                     # full resolution
│   ├── <species>/<species>_<treeID>.txt
│   ├── test/test_<id>.txt
│   └── {train,val,train_val,test}.txt
└── processed_8192/                # 8,192 points per tree
    ├── <species>/<species>_<treeID>.txt
    ├── test/test_<id>.txt
    ├── {train,val,test}.txt
    └── train_{1,5,10,20,50}p.txt  # label-efficient training subsets
```

Every tree is a text file with one `x,y,z` line per point. The species is given by the folder and file name.

- Every tree is shifted so that its minimum is at the origin.
- The labelled trees are split at random into 14,165 training and 3,542 validation trees (80 / 20). The test trees have no public labels.
- `processed_8192` keeps 8,192 points of every tree by farthest point sampling. This is done once offline, so that training does not need to sample on the fly and runs faster. All configs use it, except the `*-allpts` configs, which use `processed`.
- The 5 / 10 / 20 / 50 % subsets are 708 / 1,416 / 2,833 / 7,082 training trees. Each subset contains the smaller ones. The 1 % subset (141 trees) is the 1 % prefix of the same order, with 7 trees swapped so that every species is present.

The output is identical to our released files.

## FOR-age: age regression

1. Download `train.zip`, `val.zip`, `test.zip` and `FORage_tree_metadata_train_val.csv` of the FOR-age dataset from [Zenodo](https://zenodo.org/records/19853987) into one folder, and unzip the three zips there. This gives `train/` (1,250 trees), `val/` (271 trees) and `test/` (254 trees), one `.laz` file per tree.

2. Convert it. This needs `laspy` with a LAZ backend (`pip install "laspy[lazrs]"`) and a GPU:

    ```shell
    python tools/preprocess_forage.py \
        --src <folder with train/, val/, test/ and FORage_tree_metadata_train_val.csv> \
        --dst data/forage \
        --workers 16
    ```

    `--workers` sets how many trees are converted in parallel. It takes about 50 minutes, most of it to build the `.pth` caches (one tree at a time on one GPU). If the run is interrupted, run the same command again: trees and caches that are already written are skipped.

The output is:

```
data/forage/
├── FORage_tree_metadata_train_val.csv     # official train/val metadata, with the age of every tree
├── FORage_tree_metadata_test.csv          # sample ids of the test trees
├── pc/<tree>/coord.npy                    # one tree
├── forage_{train,val,test}_8192points_uniform.pth  # 8,192 points per tree, with its age
└── train_{5,10,20,50}p.txt                # label-efficient training subsets
```

- Every tree is shifted so that its minimum is at the origin.
- The `.pth` caches keep 8,192 points of every tree by farthest point sampling. They are built by the dataset class (`ForAgeDataset`), which would otherwise build them at the start of the first training run.
- The test trees are numbered `tree_000001.laz`, … in the Zenodo release, but the benchmark on Codabench expects predictions for their sample ids (e.g. `evo_1003_132_ALSHD`). The script renames them; the mapping is in the script.
- 9 validation trees (`pathfinder_24_MLS_*`, listed in the script) were missing from the data we used, and are skipped, so that the validation set (262 trees) is the one of our experiments.
- The 5 / 10 / 20 / 50 % subsets are 62 / 125 / 250 / 625 training trees. They are stratified by species and age, so that every subset has the age distribution of the full training set, and each contains the smaller ones.

The output is identical to our released files.
