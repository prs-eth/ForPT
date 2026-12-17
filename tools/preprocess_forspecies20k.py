"""Preprocess FOR-species20K for tree species classification.

Converts the original release (dev.zip, test.zip and tree_metadata_dev.csv from
https://zenodo.org/records/13255198, the zips unzipped into dev/ and test/)
into the ForPT layout::

    <dst>/
        processed/                      # full resolution
            <species>/<species>_<treeID>.txt
            test/test_<id>.txt
            train.txt  val.txt  train_val.txt  test.txt
        processed_8192/                 # 8,192 points per tree
            <species>/<species>_<treeID>.txt
            test/test_<id>.txt
            train.txt  val.txt  test.txt
            train_1p.txt  train_5p.txt  train_10p.txt  train_20p.txt  train_50p.txt

Every tree is a text file with one ``x,y,z`` line per point, shifted so that
its minimum is at the origin.

* The 17,707 labelled trees of ``dev`` are split 80 / 20 into train and val at
  random (seed 42). The 2,255 ``test`` trees have no public labels.
* ``processed_8192`` keeps 8,192 points of every tree by farthest point
  sampling (pointops, on all visible GPUs).

Trees that are already written are skipped, so an interrupted run can be
resumed by running the same command again.
* The 5 / 10 / 20 / 50 % subsets are prefixes of one random permutation of the
  training trees (seed 42), so each contains the smaller ones. The 1 % subset is
  the 1 % prefix in which 7 species were missing, with one tree of each missing
  species (the first in the 5 % subset) swapped in for one tree of each of the 7
  largest species, so that all 33 species are present.

Requires ``laspy`` with a LAZ backend (``pip install "laspy[lazrs]"``) and a GPU.

Example::

    python tools/preprocess_forspecies20k.py \
        --src <folder with dev/, test/ and tree_metadata_dev.csv> \
        --dst data/forspecies20k --workers 16
"""

import argparse
import csv
import os
import random
from collections import Counter
from multiprocessing import Pool

import numpy as np

NUM_POINTS = 8192
VAL_RATIO = 0.2
SUBSET_RATIOS = [1, 5, 10, 20, 50]
SEED = 42


def save_txt(path, coord):
    """Write atomically, so that an interrupted run leaves no partial file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path + ".tmp", coord, delimiter=",", fmt="%.6f")
    os.replace(path + ".tmp", path)


def convert(job):
    """Read a LAZ tree, shift it to the origin and write it as text."""
    import laspy

    src, dst = job
    if os.path.exists(dst):
        return
    las = laspy.read(src)
    pos = np.stack([las["X"], las["Y"], las["Z"]]).T * las.header.scale
    save_txt(dst, (pos - pos.min(axis=0)).astype(np.float32))


def tree_path(root, name):
    folder = "test" if name.startswith("test_") else name.rsplit("_", 1)[0]
    return os.path.join(root, folder, name + ".txt")


def write_list(path, names):
    with open(path, "w") as f:
        f.write("".join(name + "\n" for name in names))


def split_train_val(csv_path):
    """Random 80 / 20 split of the labelled trees, grouped by species."""
    by_species = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            by_species.setdefault(row["species"], []).append(row)
    samples, files = [], {}
    for species in sorted(by_species):
        for row in by_species[species]:
            name = f"{species}_{int(row['treeID'])}"
            samples.append(name)
            files[name] = os.path.splitext(os.path.basename(row["filename"]))[0]
    random.seed(SEED)
    random.shuffle(samples)
    k = int(len(samples) * (1 - VAL_RATIO))
    return samples[:k], samples[k:], files


def subsets(train):
    """Nested label-efficient subsets of the training trees."""
    np.random.seed(SEED)
    order = list(np.random.permutation(np.array(train)))
    out = {r: order[: int(len(train) * r / 100)] for r in SUBSET_RATIOS}

    # make the 1 % subset contain every species of the 5 % subset
    species = lambda name: name.rsplit("_", 1)[0]
    small, pool = out[1], out[5]
    present = {species(n) for n in small}
    missing = sorted({species(n) for n in pool} - present)
    added = [next(n for n in pool if species(n) == s) for s in missing]
    counts = Counter(species(n) for n in small)
    donors = sorted(counts, key=lambda s: (-counts[s], s))[: len(added)]
    dropped = {next(n for n in reversed(small) if species(n) == s) for s in donors}
    out[1] = [n for n in small if n not in dropped] + added
    return out


class _Trees:
    """Map-style dataset that reads full-resolution trees, for a DataLoader."""

    def __init__(self, root, names):
        self.root, self.names = root, names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.names[i], np.loadtxt(tree_path(self.root, self.names[i]), delimiter=",").astype(np.float32)


def _sample_on_gpu(rank, world, src_root, dst_root, names, workers):
    """Farthest point sampling of every world-th tree on GPU `rank`."""
    import pointops
    import torch

    torch.cuda.set_device(rank)
    names = names[rank::world]
    loader = torch.utils.data.DataLoader(
        _Trees(src_root, names), batch_size=None, num_workers=max(1, workers // world)
    )
    for i, (name, data) in enumerate(loader):
        data = data.numpy()
        with torch.no_grad():
            mask = pointops.farthest_point_sampling(
                torch.tensor(data).float().cuda(),
                torch.tensor([len(data)]).long().cuda(),
                torch.tensor([NUM_POINTS]).long().cuda(),
            )
        save_txt(tree_path(dst_root, name), data[mask.cpu()])
        if rank == 0 and ((i + 1) % 500 == 0 or i + 1 == len(names)):
            print(f"sampled {(i + 1) * world}/{len(names) * world} trees (approx.)", flush=True)


def farthest_point_sample(src_root, dst_root, names, workers):
    """Keep NUM_POINTS points of every tree by farthest point sampling, on all GPUs."""
    import torch
    import torch.multiprocessing as mp

    todo = [n for n in names if not os.path.exists(tree_path(dst_root, n))]
    print(f"sampling {len(todo)} trees ({len(names) - len(todo)} already done)", flush=True)
    if todo:
        world = torch.cuda.device_count()
        mp.spawn(_sample_on_gpu, args=(world, src_root, dst_root, todo, workers), nprocs=world)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", required=True, help="folder with dev/, test/ and tree_metadata_dev.csv")
    parser.add_argument("--dst", default="data/forspecies20k", help="output folder")
    parser.add_argument("--workers", type=int, default=8, help="trees read and written in parallel")
    args = parser.parse_args()
    full = os.path.join(args.dst, "processed")
    sampled = os.path.join(args.dst, "processed_{}".format(NUM_POINTS))

    # splits
    train, val, files = split_train_val(os.path.join(args.src, "tree_metadata_dev.csv"))
    test_files = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.src, "test")) if f.endswith(".laz"))
    test = [f"test_{f}" for f in test_files]
    files.update({f"test_{f}": f for f in test_files})

    # full resolution
    jobs = [(os.path.join(args.src, "dev", files[n] + ".laz"), tree_path(full, n)) for n in train + val]
    jobs += [(os.path.join(args.src, "test", files[n] + ".laz"), tree_path(full, n)) for n in test]
    with Pool(args.workers) as pool:
        # trees already converted by an interrupted run are skipped
        for i, _ in enumerate(pool.imap_unordered(convert, jobs, chunksize=16)):
            if (i + 1) % 1000 == 0 or i + 1 == len(jobs):
                print(f"converted {i + 1}/{len(jobs)} trees", flush=True)
    for split, names in [("train", train), ("val", val), ("train_val", train + val), ("test", test)]:
        write_list(os.path.join(full, f"{split}.txt"), names)

    # 8,192 points
    farthest_point_sample(full, sampled, train + val + test, args.workers)
    for split, names in [("train", train), ("val", val), ("test", test)]:
        write_list(os.path.join(sampled, f"{split}.txt"), names)
    for ratio, names in subsets(train).items():
        write_list(os.path.join(sampled, f"train_{ratio}p.txt"), names)

    print(f"train {len(train)}, val {len(val)}, test {len(test)} trees")
    print("subsets: " + ", ".join(f"{r}% {len(n)}" for r, n in subsets(train).items()))


if __name__ == "__main__":
    main()
