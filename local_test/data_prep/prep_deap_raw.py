"""PrC-1 on DEAP's RAW recordings -> self-describing NPZ (see npz_sr_data.py).

    # look before you leap: print channel order and event codes for one subject
    python local_test/data_prep/prep_deap_raw.py --src /DATA/EEG-MTP/DEAP-RAW --probe s01
    # full run
    python local_test/data_prep/prep_deap_raw.py --src /DATA/EEG-MTP/DEAP-RAW \
        --out outputs/deap_raw/deap_raw_prc1.npz

Why not the official preprocessed files: they are band-passed to 4-45 Hz and
re-referenced, which removes the slow, widely shared activity that makes
neighbouring electrodes predictable.  Measured on the same test subjects,
interpolation reaches ~0.66 on raw-derived data and only 0.42 on the official
files.  Keeping 0.1-100 Hz therefore raises the ceiling for every method.

Two traps this script handles, which the earlier raw-based attempt did not:
  * CHANNEL ORDER.  s01-s22 (Twente) and s23-s32 (Geneva) store channels in
    different orders.  We select and REORDER by name, so row i is the same
    electrode for every subject.
  * TRIAL BOUNDARIES.  Trials must be cut at the stimulus markers in the
    Status channel, not as fixed 60 s chunks from the start of the file, or
    the emotion labels no longer describe the data (which breaks the
    downstream evaluation).
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, firwin, filtfilt, iirnotch, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
from dataset.deap_data import DEAP_CHANNELS, SPLIT, LR_SUBSETS, lr_indices

RAW_FS, FS = 512, 128            # 128 Hz keeps windows identical to the official-file runs
TRIAL_S, WINDOW_LEN = 60, 4 * 128
HPF, LPF, NOTCH, NOTCH_Q = 0.1, 100.0, 50.0, 30.0
FLAT_STD_THRESH, VAR_Z_THRESH, CORR_THRESH, MAX_BAD = 1e-6, 5.0, 0.15, 0.2
SOFT_CLIP_VAL, STD_FLOOR = 5.0, 1e-6

p = argparse.ArgumentParser()
p.add_argument("--src", default="/DATA/EEG-MTP/DEAP-RAW")
p.add_argument("--labels", default=str(Path(__file__).resolve().parents[2]
                                      / "preprocessing/deap" / "DEAP_labels_only.npz"))
p.add_argument("--out", default="")
p.add_argument("--probe", default="", help="subject id: print channels/events and exit")
p.add_argument("--subjects", default="", help="comma list; default all found")
a = p.parse_args()

# The server's MNE calls np.in1d, which numpy 2 removed; MNE's BDF reader then
# fails before it opens the file.  Restoring the alias is enough.
if not hasattr(np, "in1d"):
    np.in1d = np.isin

import mne
mne.set_log_level("ERROR")
MONT = mne.channels.make_standard_montage("standard_1005")
POS = np.stack([MONT.get_positions()["ch_pos"][c] for c in DEAP_CHANNELS])


def open_subject(path):
    raw = mne.io.read_raw_bdf(path, preload=True, verbose=False)
    missing = [c for c in DEAP_CHANNELS if c not in raw.ch_names]
    assert not missing, f"{path.name}: channels not in file: {missing}"
    return raw


def trial_onsets(raw, name):
    """Sample index of each trial start, from the trigger channel.

    DEAP's files disagree on what that channel is called: mostly "Status",
    but some (e.g. s24) leave the name EMPTY.  So try every plausible
    candidate and keep the one that yields a code occurring ~40 times -- the
    40 video trials.  The code itself also differs between recording sites
    (3 in Twente, 4 in Geneva), so it is chosen from the data too.
    """
    cands = [c for c in raw.ch_names if c.strip().lower() == "status"]
    cands += [c for c, t in zip(raw.ch_names, raw.get_channel_types())
              if t == "stim" and c not in cands]
    cands += [c for c in raw.ch_names if c.strip() == "" and c not in cands]
    cands += [c for c in raw.ch_names[-3:] if c not in cands]   # last resort
    best = None
    for ch in cands:
        try:
            r = raw.copy().set_channel_types({ch: "stim"}, verbose=False)
            ev = mne.find_events(r, stim_channel=ch, shortest_event=1, verbose=False)
        except Exception:
            continue
        if not len(ev):
            continue
        codes, counts = np.unique(ev[:, 2], return_counts=True)
        i = int(np.argmin(np.abs(counts - 40)))
        cand = (abs(int(counts[i]) - 40), ch, int(codes[i]), int(counts[i]),
                ev[ev[:, 2] == codes[i], 0], dict(zip(codes.tolist(), counts.tolist())))
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None or best[0] > 2:
        raise ValueError(f"{name}: no trigger channel giving ~40 trial markers; "
                         f"tried {cands}, last channels {raw.ch_names[-6:]}")
    _, ch, code, n, onsets, all_codes = best
    return onsets, code, n, all_codes


if a.probe:
    f = Path(a.src) / f"{a.probe}.bdf"
    raw = open_subject(f)
    print(f"{f.name}: {raw.info['sfreq']} Hz, {len(raw.ch_names)} channels, "
          f"{raw.n_times / raw.info['sfreq']:.0f} s")
    print("file channel order (first 12):", raw.ch_names[:12])
    print("our canonical order (first 12):", list(DEAP_CHANNELS[:12]))
    same = raw.ch_names[:32] == list(DEAP_CHANNELS)
    print(f"file order == canonical order: {same}  (if False, reordering by name matters)")
    onsets, code, n, all_codes = trial_onsets(raw, a.probe)
    print("channel types (last 6):", raw.get_channel_types()[-6:])
    print(f"event codes and counts: {all_codes}")
    print(f"chosen trial-start code {code}: {n} occurrences, "
          f"first onsets (s): {(onsets[:5] / raw.info['sfreq']).round(1).tolist()}")
    raise SystemExit(0)

assert a.out, "--out is required unless --probe is used"
labels_all = np.load(a.labels)
files = sorted(Path(a.src).glob("s[0-9][0-9].bdf"))
if a.subjects:
    keep = set(a.subjects.split(","))
    files = [f for f in files if f.stem in keep]
assert files, f"no sNN.bdf files in {a.src}"

sos_hp = butter(4, HPF, btype="high", fs=RAW_FS, output="sos")
taps = firwin(337, LPF / (RAW_FS / 2))
b_n, a_n = iirnotch(NOTCH / (RAW_FS / 2), NOTCH_Q)
info = mne.create_info(list(DEAP_CHANNELS), FS, "eeg")
info.set_montage(MONT)


def detect_bad(x):
    s = x.std(axis=1); v = s ** 2
    flat = s < FLAT_STD_THRESH
    noisy = np.abs((v - np.median(v)) / (np.std(v) + 1e-8)) > VAR_Z_THRESH
    c = np.corrcoef(x); np.fill_diagonal(c, 0)
    unc = np.mean(np.abs(c), axis=1) < CORR_THRESH
    bad = flat | noisy | unc
    return bad if bad.sum() <= MAX_BAD * len(bad) else np.zeros_like(bad)


_cache = {}
def repair(x, bad):
    if not bad.any():
        return x
    key = bad.tobytes()
    if key not in _cache:
        good = np.where(~bad)[0]
        eye = np.zeros((len(bad), len(good))); eye[good, np.arange(len(good))] = 1.0
        r = mne.io.RawArray(eye, info.copy(), verbose=False)
        r.info["bads"] = [DEAP_CHANNELS[i] for i in np.where(bad)[0]]
        r.interpolate_bads(mode="accurate", reset_bads=True, verbose=False)
        _cache[key] = (good, r.get_data()[bad])
    good, M = _cache[key]
    x[bad] = M @ x[good]
    return x


SR, SID, TID, BAD, LAB, ST = [], [], [], [], [], []
report = {}
skipped = {}
for f in files:
    try:
        raw = open_subject(f)
        assert abs(raw.info["sfreq"] - RAW_FS) < 1, f"{f.name}: {raw.info['sfreq']} Hz, expected {RAW_FS}"
        onsets, code, n_ev, _ = trial_onsets(raw, f.stem)
    except Exception as e:      # one unreadable file must not cost the whole run
        skipped[f.stem] = f"{type(e).__name__}: {e}"
        print(f"{f.stem}: SKIPPED ({skipped[f.stem]})")
        continue
    order_ok = raw.ch_names[:32] == list(DEAP_CHANNELS)
    raw.pick(list(DEAP_CHANNELS))
    raw.reorder_channels(list(DEAP_CHANNELS))          # row i is the same electrode for everyone
    data = raw.get_data() * 1e6                        # volts -> microvolts
    y = labels_all[f.stem] if f.stem in labels_all.files else None
    n_trials = min(40, len(onsets))
    n_win = 0
    for t in range(n_trials):
        s0 = int(onsets[t])
        x = data[:, s0:s0 + TRIAL_S * RAW_FS]
        if x.shape[1] < TRIAL_S * RAW_FS:
            continue
        x = filtfilt(b_n, a_n, filtfilt(taps, [1.0], sosfiltfilt(sos_hp, x, axis=1), axis=1), axis=1)
        x = resample_poly(x, FS, RAW_FS, axis=1)
        bad = detect_bad(x)
        x = repair(x, bad)
        for s in range(0, x.shape[1] - WINDOW_LEN + 1, WINDOW_LEN):
            w = x[:, s:s + WINDOW_LEN]
            mu, sd = w.mean(), max(w.std(), STD_FLOOR)
            SR.append((SOFT_CLIP_VAL * np.tanh(((w - mu) / sd) / SOFT_CLIP_VAL)).astype(np.float32))
            SID.append(f.stem); TID.append(t); BAD.append(bad); ST.append((mu, sd))
            LAB.append(y[t] if y is not None else np.full(4, np.nan, np.float32))
            n_win += 1
    report[f.stem] = dict(windows=n_win, trials=n_trials, marker=int(code),
                          markers_found=int(n_ev), file_order_matches=bool(order_ok))
    print(f"{f.stem}: {n_win} windows from {n_trials} trials "
          f"(marker {code}, {n_ev} found; file order matches canonical: {order_ok})")

SR = np.stack(SR)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, SR=SR, subject_ids=np.array(SID), trial_ids=np.array(TID),
         bad_masks=np.stack(BAD), stats=np.array(ST), labels=np.stack(LAB).astype(np.float32),
         channel_names=np.array(DEAP_CHANNELS), positions=POS, fs=FS,
         split_train=np.array(SPLIT["train"]), split_val=np.array(SPLIT["val"]),
         split_test=np.array(SPLIT["test"]),
         **{f"lr_idx_{n}": lr_indices(n) for n in LR_SUBSETS})
meta = dict(n_windows=int(len(SR)), shape=list(SR.shape), fs=FS, band=[HPF, LPF],
            window_len=WINDOW_LEN, source=str(a.src), per_subject=report, skipped=skipped)
if skipped:
    print(f"WARNING: {len(skipped)} subject(s) skipped: {sorted(skipped)}")
Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: meta[k] for k in ("n_windows", "shape", "fs", "band")}, indent=2))
