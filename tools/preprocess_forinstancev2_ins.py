"""Preprocess FOR-instanceV2 for tree instance segmentation.

Converts the original release (train_val_data.zip and test_data.zip from
https://zenodo.org/records/16742708, unzipped into one folder) into the
ForPT layout::

    <dst>/
        train/<scene>/{coord,segment,instance}.npy   # 83 scenes
        val/<scene>/...                               # 17 plots
        test/<scene>/...                              # 29 plots
        train_5.txt  train_10.txt  train_20.txt  train_50.txt

``coord`` is float32 (N, 3); ``segment`` is 0 ground, 1 wood, 2 leaf;
``instance`` is the tree id (0 for ground). The processing:

* every scene is shifted by the mean of its x and y and the minimum of its z;
* the two large training plots (BlueCat and Yuchen) are rotated in XY to
  align their main axis with x and cut into 32 m x 32 m tiles;
* training scenes are grid-sampled at 0.2 m (one random point per cell);
  validation and test plots are kept whole at full resolution.

Example::

    python tools/preprocess_forinstancev2_ins.py \
        --src <folder with train_val_data/ and test_data/> \
        --dst data/forinstancev2_ins --workers 8
"""

import argparse
import os
import zlib
from multiprocessing import Pool

import numpy as np

# Training plots that are cut into tiles.
CHUNKED_PLOTS = ["BlueCat_RN_merged_trees", "Yuchen_2023_dls_merged_230209_panoptic"]
CHUNK_SIZE = 32.0
GRID_SIZE = 0.2

# Label-efficient subsets: the first 4 / 8 / 16 / 41 of these training scenes.
SUBSET_SIZES = {5: 4, 10: 8, 20: 16, 50: 41}
SUBSET_ORDER = [
    "NIBIO_MLS_MLS_Plot_107_panoptic_train",
    "Yuchen_2023_dls_merged_230209_panoptic_3_train",
    "BlueCat_RN_merged_trees_1_train",
    "BlueCat_RN_merged_trees_0_train",
    "NIBIO2_NIBIO2_plot16_annotated_train",
    "Yuchen_2023_dls_merged_230209_panoptic_2_train",
    "NIBIO2_NIBIO2_plot39_annotated_train",
    "NIBIO2_NIBIO2_plot21_annotated_train",
    "NIBIO_NIBIO_plot_21_annotated_train",
    "NIBIO_MLS_MLS_Plot_82_panoptic_train",
    "Yuchen_2023_dls_merged_230209_panoptic_10_train",
    "NIBIO_MLS_MLS_Plot_57_panoptic_train",
    "TUWIEN_TUWIEN_train_train",
    "NIBIO2_NIBIO2_plot20_annotated_train",
    "BlueCat_RN_merged_trees_8_train",
    "NIBIO2_NIBIO2_plot42_annotated_train",
    "NIBIO_NIBIO_plot_3_annotated_train",
    "NIBIO2_NIBIO2_plot14_annotated_train",
    "NIBIO2_NIBIO2_plot22_annotated_train",
    "BlueCat_RN_merged_trees_12_train",
    "NIBIO2_NIBIO2_plot9_annotated_train",
    "NIBIO_MLS_MLS_Plot_56_panoptic_train",
    "NIBIO2_NIBIO2_plot8_annotated_train",
    "NIBIO2_NIBIO2_plot43_annotated_train",
    "BlueCat_RN_merged_trees_21_train",
    "Yuchen_2023_dls_merged_230209_panoptic_9_train",
    "BlueCat_RN_merged_trees_18_train",
    "BlueCat_RN_merged_trees_23_train",
    "BlueCat_RN_merged_trees_6_train",
    "BlueCat_RN_merged_trees_17_train",
    "BlueCat_RN_merged_trees_4_train",
    "BlueCat_RN_merged_trees_9_train",
    "NIBIO2_NIBIO2_plot31_annotated_train",
    "NIBIO_NIBIO_plot_10_annotated_train",
    "BlueCat_RN_merged_trees_16_train",
    "NIBIO2_NIBIO2_plot50_annotated_train",
    "Yuchen_2023_dls_merged_230209_panoptic_6_train",
    "NIBIO2_NIBIO2_plot26_annotated_train",
    "Yuchen_2023_dls_merged_230209_panoptic_7_train",
    "NIBIO2_NIBIO2_plot55_annotated_train",
    "BlueCat_RN_merged_trees_3_train",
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


def chunk(name, vertices):
    """Cut a plot into CHUNK_SIZE x CHUNK_SIZE m tiles, after aligning it."""
    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]]).T.astype(np.float64)
    xyz = align_xy_principal(xyz)
    coord = (xyz - xyz.min(axis=0)).astype(np.float32)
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
        if not mask.any():
            continue
        tile = np.empty(int(mask.sum()), dtype=vertices.dtype)
        tile["x"], tile["y"], tile["z"] = coord[mask].T
        tile["semantic_seg"] = vertices["semantic_seg"][mask]
        tile["treeID"] = vertices["treeID"][mask]
        tiles.append((f"{name}_{len(tiles)}_train", tile))
    return tiles


def convert(vertices):
    """Centre the scene and map the labels."""
    coord = np.stack([vertices["x"], vertices["y"], vertices["z"]]).T.astype(np.float64)
    coord[:, 0] -= np.mean(coord[:, 0])
    coord[:, 1] -= np.mean(coord[:, 1])
    coord[:, 2] -= np.min(coord[:, 2])
    segment = vertices["semantic_seg"].astype(np.int64) - 1
    instance = vertices["treeID"].astype(np.int64)
    instance[segment == 0] = 0
    return coord.astype(np.float32), segment, instance


def grid_sample(coord, name):
    """Indices of one random point per GRID_SIZE cell (seeded by the scene name)."""
    cell = np.floor(coord / np.float32(GRID_SIZE)).astype(np.int64)
    cell -= cell.min(axis=0)
    dims = cell.max(axis=0) + 1
    key = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    perm = np.random.default_rng(zlib.crc32(name.encode())).permutation(len(coord))
    _, first = np.unique(key[perm], return_index=True)
    return perm[first]


def save(dst, split, name, coord, segment, instance):
    out = os.path.join(dst, split, name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "coord.npy"), coord)
    np.save(os.path.join(out, "segment.npy"), segment.astype(np.int32))
    np.save(os.path.join(out, "instance.npy"), instance.astype(np.int32))


def process(job):
    path, split, dst = job
    name = os.path.splitext(os.path.basename(path))[0]
    vertices = read_ply(path)
    plot = name[: -len("_train")]
    scenes = chunk(plot, vertices) if split == "train" and plot in CHUNKED_PLOTS else [(name, vertices)]
    for scene, data in scenes:
        coord, segment, instance = convert(data)
        if split == "train":
            keep = grid_sample(coord, scene)
            coord, segment, instance = coord[keep], segment[keep], instance[keep]
        save(dst, split, scene, coord, segment, instance)
    return f"{split}: {name} -> {len(scenes)} scene(s)"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", required=True, help="folder with train_val_data/ and test_data/")
    parser.add_argument("--dst", default="data/forinstancev2_ins", help="output folder")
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
