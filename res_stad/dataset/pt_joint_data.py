"""Joint multi-dataset loader over the shared .pt contract.

Reads the tree written by preprocessing/datasets/*_to_pt.py (see preprocessing/README.md):
    <root>/{train,val,test}/<dataset>/*.pt   +   <root>/manifest.json

Channel identity is POSITION, not index: every item carries its own electrode
coordinates, and the observed subset is chosen on the fly, so one run can mix
montages of different size (SEED-IV 62, DEAP 32, ...) without any per-dataset
code.  Batches are dataset-homogeneous (JointBatchSampler) so tensors inside a
batch share (C, T); datasets are interleaved batch by batch.

    ds = JointPTDataset(root, "train", ratios=(4, 8))
    sampler = JointBatchSampler(ds, batch_size=8, alpha=0.5)
    loader = DataLoader(ds, batch_sampler=sampler)

Item keys (K = observed channels, C = all channels, T = samples):
    sr (C,T)  lr (K,T)  lr_idx (K,)  lr_pos (K,3)  pos (C,3)
    lr_bad (K,)   observed channel was repaired in PrC-1  (STC `bad_mask`)
    valid (C,)    channel was recorded, not repaired       (score only these)
    dataset_id    int, index into ds.datasets
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

POS_SCALE = 0.12      # metres; fixed head-radius constant so positions are comparable across datasets


def farthest_point_subset(pos, n, start):
    pos = np.asarray(pos, float)
    chosen = [int(start)]
    d = np.linalg.norm(pos - pos[start], axis=1)
    while len(chosen) < n:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(pos - pos[nxt], axis=1))
    return np.array(sorted(chosen), dtype=int)


class JointPTDataset(Dataset):
    def __init__(self, root, split, datasets=None, ratios=(4,), train=None, seed=0):
        """ratios: observed fraction 1/ratio of the channels (k = ceil(C / ratio)).
        train: random start/ratio per call; defaults to split == 'train'."""
        self.root, self.ratios = Path(root), tuple(ratios)
        self.train = (split == "train") if train is None else train
        self.rng = random.Random(seed)
        rows = [r for r in json.loads((self.root / "manifest.json").read_text())
                if r["split"] == split and (datasets is None or r["dataset"] in datasets)]
        if not rows:
            raise ValueError(f"no {split} files for datasets={datasets} under {root}")
        self.datasets = sorted({r["dataset"] for r in rows})
        self.files, self.index, self.by_dataset = [], [], {d: [] for d in self.datasets}
        for r in rows:
            blob = torch.load(self.root / r["file"], map_location="cpu", weights_only=False)
            fi = len(self.files)
            self.files.append(blob)
            for w in range(blob["data"].shape[0]):
                self.by_dataset[r["dataset"]].append(len(self.index))
                self.index.append((fi, w, self.datasets.index(r["dataset"])))
        d0 = {d: self.files[self.index[v[0]][0]]["data"].shape[1:] for d, v in self.by_dataset.items()}
        print(f"JointPTDataset[{split}]: " +
              ", ".join(f"{d} {len(self.by_dataset[d])}w {tuple(d0[d])}" for d in self.datasets))

    def __len__(self):
        return len(self.index)

    def n_observed(self, n_channels, ratio):
        return max(2, int(np.ceil(n_channels / ratio)))

    def __getitem__(self, item):
        """item: int, or (int, ratio) as yielded by JointBatchSampler."""
        i, ratio = item if isinstance(item, tuple) else (item, self.ratios[0])
        fi, w, did = self.index[i]
        blob = self.files[fi]
        sr, pos = blob["data"][w], blob["channel_positions"]
        C = sr.shape[0]
        k = self.n_observed(C, ratio)
        start = self.rng.randrange(C) if self.train else int(
            np.argmax(pos[:, 1] - pos[:, 0] + pos[:, 2]))
        lr_idx = torch.from_numpy(farthest_point_subset(pos.numpy(), k, start))
        bad = blob["bad_mask"][w]
        return dict(sr=sr, lr=sr[lr_idx], lr_idx=lr_idx,
                    pos=pos / POS_SCALE, lr_pos=pos[lr_idx] / POS_SCALE,
                    lr_bad=bad[lr_idx].float(), valid=(~bad).float(),
                    dataset_id=torch.tensor(did))


class JointBatchSampler(Sampler):
    """Each batch comes from ONE dataset; datasets drawn with p ∝ n_windows**alpha
    (alpha=1 proportional, 0 uniform), so a big dataset does not drown a small one.
    One epoch = len(dataset) // batch_size batches.  The observed ratio is drawn
    per batch so every item in it has the same K."""

    def __init__(self, ds, batch_size, alpha=0.5, seed=0, shuffle=None, ratio=None):
        self.ds, self.bs = ds, batch_size
        self.det_ratio = ratio or ds.ratios[0]        # ratio used by the deterministic (non-shuffled) pass
        self.rng = random.Random(seed)
        self.shuffle = ds.train if shuffle is None else shuffle
        n = np.array([len(ds.by_dataset[d]) for d in ds.datasets], float)
        self.p = n ** alpha / (n ** alpha).sum()
        self.n_batches = max(1, len(ds) // batch_size)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        if self.shuffle:
            for _ in range(self.n_batches):
                d = self.ds.datasets[self.rng.choices(range(len(self.p)), self.p)[0]]
                ids = self.rng.sample(self.ds.by_dataset[d], min(self.bs, len(self.ds.by_dataset[d])))
                r = self.rng.choice(self.ds.ratios)
                yield [(i, r) for i in ids]
        else:                                    # deterministic: each dataset in order, first ratio
            for d in self.ds.datasets:
                ids = self.ds.by_dataset[d]
                for s in range(0, len(ids), self.bs):
                    yield [(i, self.det_ratio) for i in ids[s:s + self.bs]]
