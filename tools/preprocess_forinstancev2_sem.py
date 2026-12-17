"""Preprocess FOR-instanceV2 for semantic segmentation.

Converts the original release (train_val_data.zip and test_data.zip from
https://zenodo.org/records/16742708, unzipped into one folder) into the
ForPT layout::

    <dst>/
        train/<scene>/{coord,segment,instance}.npy   # 128 scenes
        val/<scene>/...                               # 40 scenes
        test/<scene>/...                              # 45 scenes
        train_5.txt  train_10.txt  train_20.txt  train_50.txt

``coord`` is float32 (N, 3); ``segment`` is 0 ground, 1 wood, 2 leaf;
``instance`` is the tree id, renumbered 1, 2, ... (0 for ground).

* The two large plots (BlueCat ``RN_merged_trees`` and Yuchen
  ``dls_merged_230209_panoptic``) are rotated in XY to align their main axis
  with x and cut into 20 m x 20 m tiles, in every split.
* Every scene is shifted so that its minimum is at the origin.
* Points are kept at full resolution; grid sampling is done during training.
* The region prefix of the original plot names is dropped
  (e.g. ``CULS_CULS_plot_1_annotated_train`` -> ``CULS_plot_1_annotated_train``).

Example::

    python tools/preprocess_forinstancev2_sem.py \
        --src <folder with train_val_data/ and test_data/> \
        --dst data/forinstancev2_sem --workers 8
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np

# Region prefixes of the original plot names, longest first.
REGIONS = ["Yuchen_2023", "NIBIO_MLS", "NIBIO2", "BlueCat", "NIBIO", "CULS", "RMIT", "SCION", "TUWIEN"]
# Plots that are cut into tiles (names after dropping the region prefix).
CHUNKED_PLOTS = ["RN_merged_trees", "dls_merged_230209_panoptic"]
CHUNK_SIZE = 20.0

# Label-efficient subsets: the first 6 / 12 / 25 / 64 of these training scenes.
SUBSET_SIZES = {5: 6, 10: 12, 20: 25, 50: 64}
SUBSET_ORDER = [
    "dls_merged_230209_panoptic_train_24",
    "dls_merged_230209_panoptic_train_2",
    "NIBIO2_plot14_annotated_train",
    "NIBIO2_plot9_annotated_train",
    "RN_merged_trees_train_47",
    "dls_merged_230209_panoptic_train_0",
    "RN_merged_trees_train_38",
    "MLS_Plot_56_panoptic_train",
    "dls_merged_230209_panoptic_train_28",
    "dls_merged_230209_panoptic_train_19",
    "RN_merged_trees_train_4",
    "dls_merged_230209_panoptic_train_9",
    "RN_merged_trees_train_8",
    "NIBIO2_plot39_annotated_train",
    "RN_merged_trees_train_6",
    "RN_merged_trees_train_51",
    "RN_merged_trees_train_13",
    "dls_merged_230209_panoptic_train_20",
    "NIBIO_plot_10_annotated_train",
    "RN_merged_trees_train_17",
    "RN_merged_trees_train_25",
    "RN_merged_trees_train_15",
    "RN_merged_trees_train_11",
    "NIBIO2_plot61_annotated_train",
    "dls_merged_230209_panoptic_train_12",
    "RN_merged_trees_train_24",
    "NIBIO2_plot46_annotated_train",
    "NIBIO2_plot57_annotated_train",
    "RN_merged_trees_train_21",
    "RN_merged_trees_train_46",
    "NIBIO2_plot23_annotated_train",
    "NIBIO2_plot40_annotated_train",
    "dls_merged_230209_panoptic_train_26",
    "RN_merged_trees_train_5",
    "RN_merged_trees_train_20",
    "NIBIO2_plot56_annotated_train",
    "RN_merged_trees_train_33",
    "NIBIO2_plot28_annotated_train",
    "RN_merged_trees_train_44",
    "dls_merged_230209_panoptic_train_18",
    "NIBIO2_plot26_annotated_train",
    "RN_merged_trees_train_29",
    "NIBIO2_plot45_annotated_train",
    "NIBIO2_plot51_annotated_train",
    "MLS_Plot_82_panoptic_train",
    "RN_merged_trees_train_45",
    "NIBIO_plot_21_annotated_train",
    "RN_merged_trees_train_30",
    "MLS_Plot_57_panoptic_train",
    "NIBIO2_plot8_annotated_train",
    "RN_merged_trees_train_28",
    "NIBIO2_plot24_annotated_train",
    "RN_merged_trees_train_22",
    "NIBIO2_plot22_annotated_train",
    "NIBIO2_plot38_annotated_train",
    "dls_merged_230209_panoptic_train_10",
    "RN_merged_trees_train_39",
    "NIBIO2_plot50_annotated_train",
    "RN_merged_trees_train_23",
    "RN_merged_trees_train_7",
    "RN_merged_trees_train_3",
    "dls_merged_230209_panoptic_train_7",
    "NIBIO2_plot20_annotated_train",
    "RN_merged_trees_train_48",
]

_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4",
    "uint": "u4", "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1",
    "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4",
    "float32": "f4", "float64": "f8",
}


def read_ply(path):
    """Read the vertices of a binary little-endian ply with scalar properties."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply", path
        fields, count = [], None
        while True:
            line = f.readline().decode().split()
            if not line:
                continue
            if line[0] == "format":
                assert line[1] == "binary_little_endian", f"{path}: {line[1]}"
            elif line[:2] == ["element", "vertex"]:
                count = int(line[2])
            elif line[0] == "property":
                fields.append((line[2], "<" + _PLY_TYPES[line[1]]))
            elif line[0] == "end_header":
                break
        return np.fromfile(f, dtype=np.dtype(fields), count=count)


def scene_name(stem):
    """Drop the region prefix of an original plot name."""
    for region in REGIONS:
        if stem.startswith(region + "_"):
            return stem[len(region) + 1:]
    raise ValueError(f"unknown region: {stem}")


def align_xy_principal(xyz):
    """Rotate about the centroid so that the main XY axis is the x axis."""
    centroid = xyz.mean(axis=0)
    centered = xyz - centroid
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered[:, :2].T))
    axis = eigvecs[:, np.argmax(eigvals)]
    if axis[0] < 0:
        axis = -axis
    angle = np.arctan2(axis[1], axis[0])
    rot = np.eye(3)
    rot[:2, :2] = [[np.cos(-angle), -np.sin(-angle)], [np.sin(-angle), np.cos(-angle)]]
    return centered @ rot.T + centroid


def chunk(name, coord, segment, instance):
    """Cut a plot into CHUNK_SIZE x CHUNK_SIZE m tiles, after aligning it."""
    coord = align_xy_principal(coord.astype(np.float64))
    coord = (coord - coord.min(axis=0)).astype(np.float32)
    extent = coord.max(axis=0)[:2]
    xs, ys = np.meshgrid(
        np.arange(0, extent[0], CHUNK_SIZE), np.arange(0, extent[1], CHUNK_SIZE), indexing="ij"
    )
    tiles = []
    for x, y in zip(xs.reshape(-1), ys.reshape(-1)):
        mask = (
            (coord[:, 0] >= x) & (coord[:, 0] < x + CHUNK_SIZE)
            & (coord[:, 1] >= y) & (coord[:, 1] < y + CHUNK_SIZE)
        )
        if mask.any():
            tiles.append((f"{name}_{len(tiles)}", coord[mask], segment[mask], instance[mask]))
    return tiles


def convert(coord, segment, instance):
    """Shift the scene to the origin and map the labels."""
    coord = (coord - coord.min(axis=0)).astype(np.float32)
    segment = segment.astype(np.int32) - 1
    # renumber the trees 1, 2, ... (the original ids are kept in order)
    ids, inverse = np.unique(instance, return_inverse=True)
    instance = inverse.astype(np.int64) + (0 if ids[0] == 0 else 1)
    instance[segment == 0] = 0
    return coord, segment, instance


def save(dst, split, name, coord, segment, instance):
    out = os.path.join(dst, split, name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "coord.npy"), coord)
    np.save(os.path.join(out, "segment.npy"), segment)
    np.save(os.path.join(out, "instance.npy"), instance)


def process(job):
    path, split, dst = job
    name = scene_name(os.path.splitext(os.path.basename(path))[0])
    vertices = read_ply(path)
    coord = np.stack([vertices["x"], vertices["y"], vertices["z"]]).T
    data = (coord, vertices["semantic_seg"], vertices["treeID"])
    plot = name[: -len("_" + split)]
    scenes = chunk(name, *data) if plot in CHUNKED_PLOTS else [(name, *data)]
    for scene, *data in scenes:
        save(dst, split, scene, *convert(*data))
    return f"{split}: {name} -> {len(scenes)} scene(s)"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", required=True, help="folder with train_val_data/ and test_data/")
    parser.add_argument("--dst", default="data/forinstancev2_sem", help="output folder")
    parser.add_argument("--workers", type=int, default=4, help="plots processed in parallel")
    args = parser.parse_args()

    jobs = []
    for folder, suffixes in [("train_val_data", ("train", "val")), ("test_data", ("test",))]:
        for file in sorted(os.listdir(os.path.join(args.src, folder))):
            stem = os.path.splitext(file)[0]
            split = stem.rsplit("_", 1)[-1]
            if file.endswith(".ply") and split in suffixes:
                jobs.append((os.path.join(args.src, folder, file), split, args.dst))
    # largest plots first, so that they do not end up last in the queue
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))
    with Pool(args.workers) as pool:
        for message in pool.imap_unordered(process, jobs):
            print(message, flush=True)

    for split in ["train", "val", "test"]:
        print(f"{split}: {len(os.listdir(os.path.join(args.dst, split)))} scenes")
    for percent, size in SUBSET_SIZES.items():
        names = SUBSET_ORDER[:size]
        for name in names:
            assert os.path.isdir(os.path.join(args.dst, "train", name)), name
        with open(os.path.join(args.dst, f"train_{percent}.txt"), "w") as f:
            f.write("\n".join(names) + "\n")
        print(f"train_{percent}.txt: {size} scenes")


if __name__ == "__main__":
    main()
