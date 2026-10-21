"""PrC-1 on DEAP -> one NPZ used by the MAE, STAD and the benchmark.

    python local_test/data_prep/prep_deap.py --src /DATA/EEG-MTP/DEAP \
        --out /DATA/EEG-MTP/Abhishek-new/outputs/deap/deap_prc1.npz

Input: DEAP data_preprocessed_python (sXX.dat, 128 Hz, 4-45 Hz, Geneva order).
Per trial: drop the 3 s pre-stimulus baseline, detect bad channels with
PrC-1's three rules and repair them by spherical spline, cut 4 s windows,
global z-normalise each window, tanh soft-clip at 5.  PrC-1's high-pass,
low-pass and notch are not re-applied: the release is already 4-45 Hz, and a
100 Hz low-pass / 50 Hz notch do not exist at 128 Hz.

Output: the self-describing NPZ format in res_stad/dataset/npz_sr_data.py
(plus trial_ids and per-window mean/std in `stats`).
"""
import argparse, json, os, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
from dataset.deap_data import (DEAP_CHANNELS, DEAP_FS, TRIAL_BASELINE_S, WINDOW_LEN,
                       SPLIT, LR_SUBSETS, lr_indices)

# PrC-1 constants (preprocessing/deap/FinalPrC-1.py)
FLAT_STD_THRESH = 1e-6
VAR_Z_THRESH = 5.0
CORR_THRESH = 0.15
MAX_BAD_CHANNELS = 0.2
SOFT_CLIP_VAL = 5.0
STD_FLOOR = 1e-6

p = argparse.ArgumentParser()
p.add_argument("--src", default="/DATA/EEG-MTP/DEAP")
p.add_argument("--out", required=True)
p.add_argument("--no_interp", action="store_true")
p.add_argument("--limit_trials", type=int, default=40, help="smoke tests only")
p.add_argument("--allow_partial", action="store_true", help="smoke tests only")
a = p.parse_args()

import mne
mne.set_log_level("ERROR")
info = mne.create_info(list(DEAP_CHANNELS), DEAP_FS, "eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1005"))  # raises if a name is unplaced


def detect_bad(x):
    ch_std = x.std(axis=1)
    ch_var = ch_std ** 2
    flat = ch_std < FLAT_STD_THRESH
    z = (ch_var - np.median(ch_var)) / (np.std(ch_var) + 1e-8)
    noisy = np.abs(z) > VAR_Z_THRESH
    c = np.corrcoef(x); np.fill_diagonal(c, 0)
    uncorr = np.mean(np.abs(c), axis=1) < CORR_THRESH
    bad = flat | noisy | uncorr
    return bad if bad.sum() <= MAX_BAD_CHANNELS * x.shape[0] else np.zeros_like(bad)


def repair(x, bad):
    if not bad.any():
        return x
    raw = mne.io.RawArray(x, info.copy(), verbose=False)
    raw.info["bads"] = [DEAP_CHANNELS[i] for i in np.where(bad)[0]]
    raw.interpolate_bads(mode="accurate", reset_bads=True, verbose=False)
    return raw.get_data()


files = sorted(Path(a.src).glob("s[0-9][0-9].dat"))
assert len(files) == 32 or a.allow_partial, f"expected 32 sXX.dat in {a.src}, found {len(files)}"
SR, SID, TID, BAD, ST, LAB = [], [], [], [], [], []
n_bad_trials = 0
for f in files:
    with open(f, "rb") as fh:
        dd = pickle.load(fh, encoding="latin1")
    d, labels = dd["data"], np.asarray(dd["labels"])   # (40, 40, 8064), (40, 4)
    assert d.shape[0] == 40 and d.shape[2] == 8064, f"{f.name}: {d.shape}"
    eeg = d[:a.limit_trials, :32, TRIAL_BASELINE_S * DEAP_FS:].astype(np.float64)  # (40,32,7680)
    for t, x in enumerate(eeg):
        bad = np.zeros(32, bool) if a.no_interp else detect_bad(x)
        n_bad_trials += bool(bad.any())
        x = repair(x, bad)
        for s in range(0, x.shape[1] - WINDOW_LEN + 1, WINDOW_LEN):
            w = x[:, s:s + WINDOW_LEN]
            mu, sd = w.mean(), max(w.std(), STD_FLOOR)
            w = SOFT_CLIP_VAL * np.tanh(((w - mu) / sd) / SOFT_CLIP_VAL)
            SR.append(w.astype(np.float32)); SID.append(f.stem); TID.append(t)
            BAD.append(bad); ST.append((mu, sd)); LAB.append(labels[t])
    print(f"{f.stem}: {sum(1 for s in SID if s == f.stem)} windows")

SR = np.stack(SR)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
_pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
positions = np.stack([_pos[c] for c in DEAP_CHANNELS])        # metres
np.savez(a.out, SR=SR, subject_ids=np.array(SID), trial_ids=np.array(TID),
         bad_masks=np.stack(BAD), stats=np.array(ST),
         labels=np.stack(LAB).astype(np.float32),   # valence, arousal, dominance, liking (1-9)
         channel_names=np.array(DEAP_CHANNELS), positions=positions, fs=DEAP_FS,
         split_train=np.array(SPLIT["train"]), split_val=np.array(SPLIT["val"]),
         split_test=np.array(SPLIT["test"]),
         **{f"lr_idx_{n}": lr_indices(n) for n in LR_SUBSETS})
meta = dict(n_windows=int(len(SR)), shape=list(SR.shape), fs=DEAP_FS,
            window_len=WINDOW_LEN, trials_with_bad_channels=n_bad_trials,
            interp=not a.no_interp, source=str(a.src))
Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
