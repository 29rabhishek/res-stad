"""PrC-1 on Localize-MI -> one self-describing NPZ (see npz_sr_data.py).

    python local_test/data_prep/prep_localizemi.py --root /DATA/EEG-MTP/Localize-MI \
        --out /DATA/EEG-MTP/Abhishek-new/outputs/localizemi/lmi_prc1.npz

Input: BIDS derivatives/epochs/sub-XX/eeg/ -- per run an (trials, 256, 2081)
epochs array at 8 kHz in volts, a channels.tsv with per-run good/bad status,
and the subject's digitised electrodes.tsv.  Read exactly as
local_test/benchmarks/bench_localizemi.py reads it.

Per epoch (260 ms):
  volts -> microvolts, remove each channel's mean
  50 Hz notch, 100 Hz low-pass (zero-phase), resample 8000 -> 1000 Hz,
  keep the first 256 samples (32 MAE patches of 8)
  bad channels = the run's channels.tsv 'bad' + PrC-1's three detection rules,
  repaired by spherical spline on the subject's OWN digitised positions
  global z-norm of the window, tanh soft-clip at 5
PrC-1's 1 Hz high-pass is replaced by mean removal: a 260 ms epoch holds a
quarter of one 1 Hz cycle, so the filter would act only on edge transients.
Repaired channels are recorded in bad_masks and are NOT scored as targets.
"""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
from dataset.npz_sr_data import farthest_point_subset

RAW_FS, FS, T_KEEP = 8000, 1000, 256
FLAT_STD_THRESH, VAR_Z_THRESH, CORR_THRESH, MAX_BAD = 1e-6, 5.0, 0.15, 0.2
SOFT_CLIP_VAL, STD_FLOOR = 5.0, 1e-6
SPLIT = {"train": ["sub-01", "sub-02", "sub-03", "sub-04"],
         "val": ["sub-05"], "test": ["sub-06", "sub-07"]}
LR_SIZES = (128, 64, 32, 16)          # SRGDiff's 2x / 4x / 8x / 16x on 256

p = argparse.ArgumentParser()
p.add_argument("--root", default="/DATA/EEG-MTP/Localize-MI")
p.add_argument("--out", required=True)
p.add_argument("--subjects", default=",".join(sum(SPLIT.values(), [])))
a = p.parse_args()

import mne
mne.set_log_level("ERROR")


def read_tsv(path):
    with open(path) as f:
        h = f.readline().rstrip("\n").split("\t")
        return h, [l.rstrip("\n").split("\t") for l in f if l.strip()]


def load_subject(sub):
    eeg = os.path.join(a.root, "derivatives", "epochs", sub, "eeg")
    ef = glob.glob(os.path.join(eeg, f"{sub}_task-seegstim_electrodes.tsv"))
    assert ef, f"no electrodes.tsv for {sub} in {eeg}"
    h, rows = read_tsv(ef[0])
    names = [r[h.index("name")] for r in rows]
    pos = np.array([[float(r[h.index(c)]) for c in "xyz"] for r in rows])
    if np.abs(pos).max() > 1.0:          # millimetres -> metres
        pos = pos / 1000.0
    runs = []
    for rf in sorted(glob.glob(os.path.join(eeg, f"{sub}_task-seegstim_run-*_epochs.npy"))):
        run = re.search(r"run-(\d+)", rf).group(1)
        ch, crow = read_tsv(os.path.join(eeg, f"{sub}_task-seegstim_run-{run}_channels.tsv"))
        status = {r[ch.index("name")]: r[ch.index("status")].lower() for r in crow}
        bad = np.array([status.get(n, "good") != "good" for n in names])
        ep = np.load(rf, mmap_mode="r")
        assert ep.shape[1] == len(names), f"{rf}: {ep.shape[1]} rows vs {len(names)} electrodes"
        runs.append((run, bad, ep))
    assert runs, f"no epochs for {sub}"
    return names, pos, runs


sos_lp = butter(4, 100, btype="low", fs=RAW_FS, output="sos")
b_n, a_n = iirnotch(50, 30, fs=RAW_FS)


def detect_bad(x):
    s = x.std(axis=1); v = s ** 2
    flat = s < FLAT_STD_THRESH
    noisy = np.abs((v - np.median(v)) / (np.std(v) + 1e-8)) > VAR_Z_THRESH
    c = np.corrcoef(x); np.fill_diagonal(c, 0)
    unc = np.nanmean(np.abs(c), axis=1) < CORR_THRESH
    bad = flat | noisy | unc
    return bad if bad.sum() <= MAX_BAD * len(bad) else np.zeros_like(bad)


_cache = {}
def spline_matrix(sub, info, bad):
    """Linear map good -> bad channels, computed once per (subject, bad set)."""
    key = (sub, bad.tobytes())
    if key not in _cache:
        good = np.where(~bad)[0]
        eye = np.zeros((len(bad), len(good))); eye[good, np.arange(len(good))] = 1.0
        raw = mne.io.RawArray(eye, info, verbose=False)
        raw.info["bads"] = [info.ch_names[i] for i in np.where(bad)[0]]
        raw.interpolate_bads(mode="accurate", reset_bads=True, verbose=False)
        _cache[key] = (good, raw.get_data()[bad])        # (n_bad, n_good)
    return _cache[key]


subs = a.subjects.split(",")
canon, all_pos = None, []
SR, SID, BAD, RUN = [], [], [], []
for sub in subs:
    names, pos, runs = load_subject(sub)
    if canon is None:
        canon = names
    perm = np.array([names.index(n) for n in canon])     # reorder to sub-01's order
    assert sorted(names) == sorted(canon), f"{sub}: electrode names differ from {subs[0]}"
    pos = pos[perm]; all_pos.append(pos)
    info = mne.create_info(list(canon), FS, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(canon, pos)), coord_frame="head"))
    n_sub = 0
    for run, bad_run, ep in runs:
        bad_run = bad_run[perm]
        for e in ep:
            x = np.asarray(e, dtype=np.float64)[perm] * 1e6            # uV
            x = x - x.mean(axis=1, keepdims=True)
            x = filtfilt(b_n, a_n, sosfiltfilt(sos_lp, x, axis=1), axis=1)
            x = resample_poly(x, FS, RAW_FS, axis=1)[:, :T_KEEP]
            assert x.shape[1] == T_KEEP, f"epoch too short after resampling: {x.shape}"
            g = np.where(~bad_run)[0]            # PrC-1 detection on recorded channels only
            bad = bad_run.copy(); bad[g[detect_bad(x[g])]] = True
            if bad.any():
                good, M = spline_matrix(sub, info, bad)
                x[bad] = M @ x[good]
            mu, sd = x.mean(), max(x.std(), STD_FLOOR)
            SR.append((SOFT_CLIP_VAL * np.tanh(((x - mu) / sd) / SOFT_CLIP_VAL)).astype(np.float32))
            SID.append(sub); BAD.append(bad); RUN.append(int(run)); n_sub += 1
    print(f"{sub}: {n_sub} windows, {len(runs)} runs, "
          f"repaired {np.mean([b.mean() for b, s in zip(BAD, SID) if s == sub]):.1%} of channels")

positions = np.mean(all_pos, axis=0)
missing = [s for s in sum(SPLIT.values(), []) if s not in subs]
if missing:
    print(f"WARNING: split subjects not processed: {missing}")
lr = {f"lr_idx_{n}": farthest_point_subset(positions, n) for n in LR_SIZES}
SR = np.stack(SR)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, SR=SR, subject_ids=np.array(SID), run_ids=np.array(RUN),
         bad_masks=np.stack(BAD), channel_names=np.array(canon), positions=positions,
         fs=FS, split_train=np.array(SPLIT["train"]), split_val=np.array(SPLIT["val"]),
         split_test=np.array(SPLIT["test"]), **lr)
meta = dict(n_windows=int(len(SR)), shape=list(SR.shape), fs=FS,
            repaired_fraction=float(np.stack(BAD).mean()),
            per_subject={s: int(sum(1 for x in SID if x == s)) for s in subs},
            split=SPLIT, lr_sizes=list(LR_SIZES), source=a.root)
Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
