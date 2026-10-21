"""Self-describing NPZ datasets for spatial super-resolution (DEAP, Localize-MI).

Each prep script (local_test/data_prep/prep_deap.py, local_test/data_prep/prep_localizemi.py)
writes one NPZ holding everything the MAE, STAD and the benchmark need, so the
channel order, electrode positions, observed subset and subject split cannot
drift between scripts:

    SR            (N, C, T) float32  PrC-1 windows
    subject_ids   (N,)               subject of each window
    bad_masks     (N, C) bool        channel was repaired by spline, not recorded
    channel_names (C,)
    positions     (C, 3) metres      electrode coordinates, same order as SR
    fs            int
    split_train / split_val / split_test   subject lists
    lr_idx_<n>    observed-channel indices for n observed electrodes
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def split_indices(npz_path, split):
    """Window indices for 'train'/'val'/'test' under either protocol.

    CROSS-SUBJECT (default): the file stores subject lists; test subjects are
    never seen in training.  Harder, and what generalisation to a new person
    actually means.
    WITHIN-SUBJECT: the file stores window indices (split_idx_*), so windows of
    the same people appear in train and test.  This is the protocol the
    published EEG-SR papers appear to use ("80/20 split"), and it scores much
    higher because the model can learn each person's spatial pattern.
    """
    z = np.load(npz_path, allow_pickle=False)
    key = f"split_idx_{split}"
    if key in z.files:
        return z[key].astype(int)
    subs = [str(x) for x in z[f"split_{split}"]]
    return np.where(np.isin(z["subject_ids"].astype(str), subs))[0]


def split_mode(npz_path):
    z = np.load(npz_path, allow_pickle=False)
    return "within-subject" if "split_idx_train" in z.files else "cross-subject"


def make_window_split(subject_ids, trial_ids=None, frac=(0.8, 0.1, 0.1), seed=2024):
    """Within-subject split, grouped by trial so no trial straddles the split.

    Splitting individual windows at random would put neighbouring windows of
    the same trial on both sides, which is leakage even by this protocol's
    standards.  Grouping by (subject, trial) avoids that.
    """
    rng = np.random.default_rng(seed)
    sid = np.asarray(subject_ids).astype(str)
    tid = np.zeros(len(sid), int) if trial_ids is None else np.asarray(trial_ids)
    keys = np.array([f"{a}|{b}" for a, b in zip(sid, tid)])
    out = {k: [] for k in ("train", "val", "test")}
    for s in np.unique(sid):                      # split inside each subject
        ks = np.unique(keys[sid == s]); rng.shuffle(ks)
        n_tr = int(round(frac[0] * len(ks))); n_va = int(round(frac[1] * len(ks)))
        if len(ks) >= 3:      # never leave val or test empty for a subject
            n_va = max(1, n_va)
            n_tr = min(n_tr, len(ks) - n_va - 1)
        for name, part in (("train", ks[:n_tr]), ("val", ks[n_tr:n_tr + n_va]),
                           ("test", ks[n_tr + n_va:])):
            out[name].append(np.where(np.isin(keys, part))[0])
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def load_meta(npz_path):
    z = np.load(npz_path, allow_pickle=False)
    lr = {int(k.split('_')[-1]): z[k].astype(int) for k in z.files if k.startswith('lr_idx_')}
    return dict(names=[str(n) for n in z['channel_names']],
                positions=z['positions'].astype(np.float64),
                fs=int(z['fs']),
                split={s: [str(x) for x in z[f'split_{s}']] for s in ('train', 'val', 'test')},
                lr=lr)


def lr_indices(npz_path, n_lr):
    lr = load_meta(npz_path)['lr']
    if n_lr not in lr:
        raise ValueError(f"{npz_path} has no observed set for {n_lr} channels; "
                         f"available: {sorted(lr)}")
    return lr[n_lr]


def farthest_point_subset(pos, n, start=None):
    """Deterministic, spatially even subset of n electrodes."""
    pos = np.asarray(pos, float)
    if start is None:                       # most frontal-left-top point: stable
        start = int(np.argmax(pos[:, 1] - pos[:, 0] + pos[:, 2]))
    chosen = [start]
    d = np.linalg.norm(pos - pos[start], axis=1)
    while len(chosen) < n:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(pos - pos[nxt], axis=1))
    return np.array(sorted(chosen), dtype=int)


class NPZSTADDataset(Dataset):
    """Batches in SEED4STADDataset's format: dict(lr, hr, sr, bad_mask, valid).

    hr == sr: the MAE is trained on all channels, so diffusion runs at the
    target resolution (as in the fixed SEED-IV run with hr_channels=62).
    bad_mask: repaired channels among the OBSERVED ones (STAD's input mask).
    valid:    recorded (not repaired) channels over the full montage -- the
              benchmark scores only these, so spline-filled targets don't count.
    """

    def __init__(self, npz_path, split, lr_channels):
        meta = load_meta(npz_path)
        subjects = meta['split'][split]
        z = np.load(npz_path, allow_pickle=False)
        sid = z['subject_ids'].astype(str)
        keep = np.zeros(len(sid), bool)
        keep[split_indices(npz_path, split)] = True
        if not keep.any():
            raise ValueError(f"no windows for split {split!r} ({subjects})")
        self.sr_samples = z['SR'][keep].astype(np.float32)
        self.lr_indices = lr_indices(npz_path, lr_channels)
        self.lr_samples = np.ascontiguousarray(self.sr_samples[:, self.lr_indices, :])
        bad = z['bad_masks'][keep].astype(bool)
        self.valid = ~bad
        self.bad_masks = bad[:, self.lr_indices].astype(np.float32)
        self.subject_ids = sid[keep]
        self.labels = z['labels'][keep] if 'labels' in z.files else None
        self.trial_ids = z['trial_ids'][keep] if 'trial_ids' in z.files else None
        self.names, self.positions = meta['names'], meta['positions']
        print(f"{split}: {len(self.sr_samples)} windows "
              f"[{split_mode(npz_path)}], {len(set(self.subject_ids))} subjects, "
              f"C={self.sr_samples.shape[1]}, T={self.sr_samples.shape[2]}, "
              f"LR={lr_channels}, repaired channels {bad.mean():.1%}")

    def __len__(self):
        return len(self.sr_samples)

    def __getitem__(self, i):
        sr = torch.from_numpy(self.sr_samples[i])
        return {'lr': torch.from_numpy(self.lr_samples[i]), 'hr': sr, 'sr': sr,
                'bad_mask': torch.from_numpy(self.bad_masks[i]),
                'valid': torch.from_numpy(self.valid[i])}
