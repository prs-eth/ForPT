"""Preprocess FOR-age for tree age regression.

Converts the original release (train.zip, val.zip, test.zip and
FORage_tree_metadata_train_val.csv from https://zenodo.org/records/19853987,
the zips unzipped into train/, val/ and test/) into the ForPT layout::

    <dst>/
        FORage_tree_metadata_train_val.csv     # official metadata (copied)
        FORage_tree_metadata_test.csv          # sampleID and file of the test trees
        pc/<name>/coord.npy                    # one tree, float32 (N, 3)
        forage_{train,val,test}_8192points_uniform.pth
        train_5p.txt  train_10p.txt  train_20p.txt  train_50p.txt

* Every tree is shifted so that its minimum is at the origin.
* ``forage_*_8192points_uniform.pth`` cache 8,192 points of every tree, by
  farthest point sampling, with its age. They are built by ``ForAgeDataset``
  itself, which would otherwise build them at the start of the first training
  run (this needs a GPU).
* The test trees are numbered tree_000001.laz ... in the Zenodo release, while
  the benchmark (Codabench) expects their sample ids, e.g. evo_1003_132_ALSHD.
  They are renamed with TEST_NAMES below.
* 9 validation trees (SKIPPED_VAL) were missing from the data we used in the
  paper, and are skipped, so that the validation set (262 trees) is the same.
* The 5 / 10 / 20 / 50 % subsets are stratified jointly by species and age, and
  nested (each contains the smaller ones). They are drawn in the row order of
  the metadata table we used, which lists the valer_20_ALSHD trees last.

Example::

    python tools/preprocess_forage.py \
        --src <folder with train/, val/, test/ and FORage_tree_metadata_train_val.csv> \
        --dst data/forage --workers 16
"""

import argparse
import csv
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np

METADATA = "FORage_tree_metadata_train_val.csv"
TEST_METADATA = "FORage_tree_metadata_test.csv"
NUM_POINTS = 8192
SUBSET_RATIOS = [5, 10, 20, 50]
N_AGE_BINS = 10
SEED = 42

# Validation trees that were missing from the data used in the paper.
SKIPPED_VAL = [
    "pathfinder_24_MLS_masan_6_pine_103",
    "pathfinder_24_MLS_masan_36_pine_49",
    "pathfinder_24_MLS_masan_130_pine_71",
    "pathfinder_24_MLS_masan_299_pine_65",
    "pathfinder_24_MLS_masan_315_pine_58",
    "pathfinder_24_MLS_masan_327_pine_65",
    "pathfinder_24_MLS_norskogen_1473_pine_82",
    "pathfinder_24_MLS_norskogen_1605_pine_74",
    "pathfinder_24_MLS_norskogen_1606_pine_111",
]

# Sample ids of the test trees, in the order of FORage_tree_metadata_test.csv.
# The Zenodo release numbers them tree_000001, tree_000002, ... in this order
# sorted by project and modality (see zenodo_test_order).
TEST_NAMES = [
    "evo_1003_132_ALSHD", "evo_1003_146_ALSHD", "evo_1003_163_ALSHD", "evo_1003_169_ALSHD",
    "evo_1003_172_ALSHD", "evo_1003_72_ALSHD", "evo_1003_98_ALSHD", "evo_1042_111_ALSHD",
    "evo_1042_119_ALSHD", "evo_1042_159_ALSHD", "evo_1042_163_ALSHD", "evo_1042_171_ALSHD",
    "evo_1042_75_ALSHD", "evo_1042_82_ALSHD", "evo_1051_113_ALSHD", "evo_1051_157_ALSHD",
    "evo_1051_164_ALSHD", "evo_1051_200_ALSHD", "evo_1051_94_ALSHD", "evo_1057_11_ALSHD",
    "evo_1057_35_ALSHD", "evo_1057_39_ALSHD", "evo_1057_71_ALSHD", "evo_1057_80_ALSHD",
    "evo_1057_84_ALSHD", "evo_1085_115_ALSHD", "evo_1085_190_ALSHD", "evo_1085_216_ALSHD",
    "evo_1085_283_ALSHD", "evo_1085_304_ALSHD", "evo_1090_109_ALSHD", "evo_1090_124_ALSHD",
    "evo_1090_129_ALSHD", "evo_1090_131_ALSHD", "evo_1090_72_ALSHD", "evo_1090_81_ALSHD",
    "evo_1090_83_ALSHD", "evo_1117_180_ALSHD", "evo_1117_182_ALSHD", "evo_1117_217_ALSHD",
    "evo_1117_242_ALSHD", "evo_1117_243_ALSHD", "evo_1117_71_ALSHD", "evo_1118_101_ALSHD",
    "evo_1118_135_ALSHD", "evo_1118_137_ALSHD", "evo_1118_161_ALSHD", "evo_1118_162_ALSHD",
    "evo_1118_63_ALSHD", "evo_1118_73_ALSHD", "evo_1118_78_ALSHD", "evo_2054_132_ALSHD",
    "evo_2054_137_ALSHD", "evo_2054_140_ALSHD", "evo_2054_165_ALSHD", "evo_2054_171_ALSHD",
    "evo_2054_90_ALSHD", "evo_2054_97_ALSHD", "evo_2092_103_ALSHD", "evo_2092_66_ALSHD",
    "evo_2092_68_ALSHD", "evo_2092_72_ALSHD", "evo_2092_92_ALSHD", "evo_2092_93_ALSHD",
    "evo_2092_94_ALSHD", "evo_2113_105_ALSHD", "evo_2113_156_ALSHD", "evo_2113_162_ALSHD",
    "evo_2113_178_ALSHD", "evo_2113_190_ALSHD", "evo_2113_225_ALSHD", "evo_2113_230_ALSHD",
    "evo_2113_259_ALSHD", "evo_1003_132_TLS", "evo_1003_146_TLS", "evo_1003_163_TLS",
    "evo_1003_169_TLS", "evo_1003_172_TLS", "evo_1003_72_TLS", "evo_1003_98_TLS",
    "evo_1042_111_TLS", "evo_1042_119_TLS", "evo_1042_159_TLS", "evo_1042_163_TLS",
    "evo_1042_171_TLS", "evo_1042_75_TLS", "evo_1042_82_TLS", "evo_1051_113_TLS",
    "evo_1051_157_TLS", "evo_1051_164_TLS", "evo_1051_200_TLS", "evo_1051_94_TLS",
    "evo_1057_11_TLS", "evo_1057_35_TLS", "evo_1057_39_TLS", "evo_1057_71_TLS", "evo_1057_80_TLS",
    "evo_1057_84_TLS", "evo_1085_190_TLS", "evo_1085_216_TLS", "evo_1085_283_TLS",
    "evo_1085_304_TLS", "evo_1090_109_TLS", "evo_1090_124_TLS", "evo_1090_129_TLS",
    "evo_1090_131_TLS", "evo_1090_72_TLS", "evo_1090_81_TLS", "evo_1090_83_TLS", "evo_1117_180_TLS",
    "evo_1117_182_TLS", "evo_1117_217_TLS", "evo_1117_242_TLS", "evo_1117_243_TLS",
    "evo_1117_71_TLS", "evo_1118_101_TLS", "evo_1118_135_TLS", "evo_1118_137_TLS",
    "evo_1118_161_TLS", "evo_1118_162_TLS", "evo_1118_63_TLS", "evo_1118_73_TLS", "evo_1118_78_TLS",
    "evo_2054_132_TLS", "evo_2054_137_TLS", "evo_2054_140_TLS", "evo_2054_165_TLS",
    "evo_2054_171_TLS", "evo_2054_90_TLS", "evo_2054_97_TLS", "evo_2092_103_TLS", "evo_2092_66_TLS",
    "evo_2092_68_TLS", "evo_2092_72_TLS", "evo_2092_92_TLS", "evo_2092_93_TLS", "evo_2092_94_TLS",
    "evo_2113_105_TLS", "evo_2113_156_TLS", "evo_2113_162_TLS", "evo_2113_178_TLS",
    "evo_2113_190_TLS", "evo_2113_225_TLS", "evo_2113_230_TLS", "evo_2113_259_TLS",
    "handegard2021_38NR_1_MLS", "handegard2021_38NR_2_MLS", "handegard2021_38NR_3_MLS",
    "handegard2021_38NR_5_MLS", "lillomarka_X1102_64_ALSHD", "lillomarka_X1102_65_ALSHD",
    "lillomarka_X1102_66_ALSHD", "lillomarka_X1102_67_ALSHD", "lillomarka_X1102_69_ALSHD",
    "lillomarka_X1102_70_ALSHD", "lillomarka_X1102_71_ALSHD", "lillomarka_X1102_72_ALSHD",
    "lillomarka_X1102_73_ALSHD", "lillomarka_X1106_101_ALSHD", "lillomarka_X1106_102_ALSHD",
    "lillomarka_X1106_103_ALSHD", "lillomarka_X1106_104_ALSHD", "lillomarka_X1106_105_ALSHD",
    "lillomarka_X1106_106_ALSHD", "lillomarka_X1106_107_ALSHD", "lillomarka_X1106_108_ALSHD",
    "lillomarka_X1102_64_MLS", "lillomarka_X1102_65_MLS", "lillomarka_X1102_66_MLS",
    "lillomarka_X1102_67_MLS", "lillomarka_X1102_69_MLS", "lillomarka_X1102_70_MLS",
    "lillomarka_X1102_71_MLS", "lillomarka_X1102_72_MLS", "lillomarka_X1102_73_MLS",
    "lillomarka_X1106_101_MLS", "lillomarka_X1106_102_MLS", "lillomarka_X1106_103_MLS",
    "lillomarka_X1106_104_MLS", "lillomarka_X1106_105_MLS", "lillomarka_X1106_106_MLS",
    "lillomarka_X1106_107_MLS", "lillomarka_X1106_108_MLS", "skar_18_7_ALSHD", "skar_18_8_ALSHD",
    "skar_19_25_ALSHD", "skar_19_2_ALSHD", "skar_19_7_ALSHD", "skar_3_10_ALSHD", "skar_3_17_ALSHD",
    "skar_4_3_ALSHD", "skar_5_12_ALSHD", "skar_5_1_ALSHD", "valer_P10_1_MLS", "valer_P178_1_MLS",
    "valer_P178_2_MLS", "valer_P2_1_MLS", "valer_P2_2_MLS", "valer_P2_3_MLS", "valer_P46_1_MLS",
    "valer_P46_2_MLS", "valer_P46_3_MLS", "valer_P48_1_MLS", "valer_P48_2_MLS", "valer_P48_3_MLS",
    "valer_P48_4_MLS", "valer_P48_5_MLS", "valer_P48_6_MLS", "valer_P48_7_MLS", "valer_P50_1_MLS",
    "valer_P50_2_MLS", "valer_P50_3_MLS", "valer_P55_1_MLS", "valer_P55_4_MLS", "valer_P65_1_MLS",
    "valer_P69_1_MLS", "valer_P69_2_MLS", "valer_P88_1_MLS", "valer_P88_2_MLS", "valer_P88_3_MLS",
    "valer_P96_1_MLS", "valer_P96_2_MLS", "valer_P96_3_MLS", "valer_P96_4_MLS", "valer_P10_1_ALSHD",
    "valer_P178_1_ALSHD", "valer_P178_2_ALSHD", "valer_P2_1_ALSHD", "valer_P2_2_ALSHD",
    "valer_P2_3_ALSHD", "valer_P46_1_ALSHD", "valer_P46_2_ALSHD", "valer_P46_3_ALSHD",
    "valer_P48_1_ALSHD", "valer_P48_2_ALSHD", "valer_P48_3_ALSHD", "valer_P48_4_ALSHD",
    "valer_P48_5_ALSHD", "valer_P48_6_ALSHD", "valer_P48_7_ALSHD", "valer_P50_1_ALSHD",
    "valer_P50_2_ALSHD", "valer_P50_3_ALSHD", "valer_P55_4_ALSHD", "valer_P65_1_ALSHD",
    "valer_P69_1_ALSHD", "valer_P69_2_ALSHD", "valer_P88_1_ALSHD", "valer_P88_2_ALSHD",
    "valer_P88_3_ALSHD", "valer_P96_1_ALSHD", "valer_P96_2_ALSHD", "valer_P96_3_ALSHD",
    "valer_P96_4_ALSHD",
]


def zenodo_test_order():
    """TEST_NAMES in the order of the Zenodo test files tree_000001, tree_000002, ..."""
    return sorted(TEST_NAMES, key=lambda name: (name.split("_")[0], name.split("_")[-1]))


def convert(job):
    """Read a LAZ tree, shift it to the origin and save it as coord.npy."""
    import laspy

    src, dst = job
    if os.path.exists(dst):
        return
    las = laspy.read(src)
    pos = np.stack([las["X"], las["Y"], las["Z"]]).T * las.header.scale
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.save(dst + ".tmp.npy", (pos - pos.min(axis=0)).astype(np.float32))
    os.replace(dst + ".tmp.npy", dst)


def subsets(rows):
    """Nested subsets of the training trees, stratified by species and age.

    Rank-based age bins; every (species, age bin) stratum is shuffled and its
    trees get the keys 0.5/n, 1.5/n, ..., so that every prefix of the order
    sorted by key has the species and age distribution of the full set.
    """
    rng = np.random.RandomState(SEED)
    n = len(rows)
    files = np.array([row["file"] for row in rows])
    ages = np.array([int(row["age"]) for row in rows])
    order = np.lexsort((rng.permutation(n), ages))
    age_bin = np.empty(n, dtype=np.int64)
    for b, idx in enumerate(np.array_split(order, N_AGE_BINS)):
        age_bin[idx] = b
    strata = {}
    for i, row in enumerate(rows):
        strata.setdefault((row["species"], int(age_bin[i])), []).append(i)
    key = np.empty(n)
    for stratum in sorted(strata):
        idx = rng.permutation(np.array(strata[stratum]))
        key[idx] = (np.arange(len(idx)) + 0.5) / len(idx)
    names = files[np.lexsort((rng.permutation(n), key))]
    return {ratio: names[: int(round(n * ratio / 100))].tolist() for ratio in SUBSET_RATIOS}


def build_caches(dst):
    """Let ForAgeDataset sample 8,192 points per tree and save its caches."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from forpt.datasets.forage import ForAgeDataset

    for split, metadata in [("train", METADATA), ("val", METADATA), ("test", TEST_METADATA)]:
        dataset = ForAgeDataset(split=split, data_root=dst, metadata_file=metadata, num_points=NUM_POINTS)
        print(f"{split}: {len(dataset.data_cache)} trees cached", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", required=True, help="folder with train/, val/, test/ and the metadata csv")
    parser.add_argument("--dst", default="data/forage", help="output folder")
    parser.add_argument("--workers", type=int, default=8, help="trees converted in parallel")
    args = parser.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    pc = os.path.join(args.dst, "pc")

    # metadata
    shutil.copy(os.path.join(args.src, METADATA), os.path.join(args.dst, METADATA))
    with open(os.path.join(args.src, METADATA)) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(args.dst, TEST_METADATA), "w") as f:
        f.write("sampleID,file\n" + "".join(f"{name},{name}.laz\n" for name in TEST_NAMES))

    # point clouds
    skipped = set(SKIPPED_VAL)
    jobs = []
    for row in rows:
        name = os.path.splitext(row["file"])[0]
        if name not in skipped:
            jobs.append((os.path.join(args.src, row["split"], row["file"]), os.path.join(pc, name, "coord.npy")))
    for i, name in enumerate(zenodo_test_order()):
        jobs.append((os.path.join(args.src, "test", f"tree_{i + 1:06d}.laz"), os.path.join(pc, name, "coord.npy")))
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, jobs, chunksize=8)):
            if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                print(f"converted {i + 1}/{len(jobs)} trees", flush=True)

    # label-efficient subsets, in the row order of the metadata table used in the paper
    train = [row for row in rows if row["split"] == "train"]
    train = [r for r in train if not r["file"].startswith("valer_20_ALSHD")] + [
        r for r in train if r["file"].startswith("valer_20_ALSHD")
    ]
    for ratio, names in subsets(train).items():
        with open(os.path.join(args.dst, f"train_{ratio}p.txt"), "w") as f:
            f.write("".join(name + "\n" for name in names))
        print(f"train_{ratio}p.txt: {len(names)} trees")

    build_caches(args.dst)


if __name__ == "__main__":
    main()
