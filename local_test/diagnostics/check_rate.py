#!/usr/bin/env python3
"""Step 0: confirm the true sample rate of the SEED-IV files you fetched.

Everything downstream depends on this.  The pipeline assumes 200 Hz (the
documented rate for the distributed eeg_raw_data); if that is wrong, the
window length, every filter cutoff and every spectral estimate are wrong by a
constant factor -- silently, with no exception raised.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

CANDIDATES = (128, 160, 200, 250, 256, 500, 512, 1000)
# SEED-IV: 5 s fixation + ~120 s clip + 45 s self-assessment + 15 s rest.
PLAUSIBLE = (60.0, 200.0)


def main() -> int:
    base = os.environ.get(
        "SEED4_BASE_DIR", str(Path(__file__).resolve().parents[1] / "data" / "seed4")
    )
    root = Path(base) / "eeg_raw_data"
    files = sorted(glob.glob(str(root / "*" / "*.mat")))
    if not files:
        print(f"No .mat files under {root}")
        print("Set SEED4_BASE_DIR to the dataset root, e.g.")
        print("    SEED4_BASE_DIR=/DATA/EEG-MTP/seed4 python3 local_test/diagnostics/check_rate.py")
        return 1
    print(f"Reading from {root}  ({len(files)} .mat files)")

    for path in files[:2]:
        mat = loadmat(path)
        keys = [k for k in mat if not k.startswith("__")]
        print(f"\n{Path(path).name}: {len(keys)} trial arrays")

        durations = {fs: [] for fs in CANDIDATES}
        for key in keys:
            arr = mat[key]
            arr = arr if arr.shape[0] == 62 else arr.T
            if arr.shape[0] != 62:
                print(f"  WARNING {key}: shape {mat[key].shape} has no 62-channel axis")
                continue
            for fs in CANDIDATES:
                durations[fs].append(arr.shape[1] / fs)

        n_samples = [
            (mat[k] if mat[k].shape[0] == 62 else mat[k].T).shape[1] for k in keys
        ]
        print(f"  samples per trial: min={min(n_samples)} max={max(n_samples)}")
        print(f"  {'rate':>7}  {'mean duration':>14}   verdict")
        for fs in CANDIDATES:
            mean = float(np.mean(durations[fs]))
            ok = PLAUSIBLE[0] <= mean <= PLAUSIBLE[1]
            print(f"  {fs:>5} Hz  {mean:>12.1f} s   {'PLAUSIBLE' if ok else ''}")

    # --- the decisive test ------------------------------------------------
    median = int(np.median(n_samples))
    print("\n" + "=" * 62)
    print("  VERDICT")
    print("=" * 62)
    print(f"  median samples per trial: {median:,}\n")
    print("  Two documents in this repo disagree:")
    print("    SEED4_DATA_STRUCTURE.md -> 512 Hz raw, 250 Hz processed, 1000/window")
    print("    Dataset spec PDF        -> 200 Hz distributed, 800/window")
    print("    (SRGDiff, ICLR 2026, reports 62 x 800 for SEED-IV)\n")

    d512, d200 = median / 512, median / 200
    if abs(median - 47104) < 6000:
        print(f"  -> {median:,} samples = {d512:.0f} s at 512 Hz.")
        print("     SEED4_DATA_STRUCTURE.md is CORRECT. Revert the pipeline:")
        print("       FinalPrC-1.py:  RAW_FS = 512, TARGET_FS = 250, LPF = 100")
        print("       window becomes 1000 samples again; MAE time_len = 1000.")
    elif abs(median - 24000) < 6000:
        print(f"  -> {median:,} samples = {d200:.0f} s at 200 Hz.")
        print("     The spec PDF is CORRECT. The pipeline is already right:")
        print("       RAW_FS = 200, TARGET_FS = 200, window = 800 samples.")
        print("     SEED4_DATA_STRUCTURE.md is stale and should be corrected.")
    else:
        print(f"  -> {median:,} samples matches neither hypothesis cleanly")
        print(f"     ({d512:.0f} s at 512 Hz, {d200:.0f} s at 200 Hz).")
        print("     Check the plausible-rate table above and set RAW_FS to the")
        print("     rate that gives a sensible trial duration.")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
