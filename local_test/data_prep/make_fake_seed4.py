#!/usr/bin/env python3
"""Generate SEED-IV-shaped .mat files, for testing without server access.

Not real EEG, but it has the properties the pipeline exercises: 62 channels at
200 Hz, distance-dependent inter-channel correlation from simulated dipoles, a
1/f spectral tilt, occasional frontal blink artifacts, and the same key naming
and array orientation as the real files.

  python3 local_test/data_prep/make_fake_seed4.py --subjects 3 --seconds 40
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import savemat


def montage_positions(n=62, seed=0):
    """Roughly head-shaped 3-D coordinates; exact layout is not important."""
    rng = np.random.default_rng(seed)
    phi = np.arccos(1 - 2 * (np.arange(n) + 0.5) / n)
    theta = np.pi * (1 + 5**0.5) * np.arange(n)
    pos = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta),
                    np.cos(phi)], axis=1)
    return pos[pos[:, 2] > -0.35][:n] if (pos[:, 2] > -0.35).sum() >= n else pos


def make_trial(rng, positions, seconds, fs, n_sources=12):
    n = int(seconds * fs)
    t = np.arange(n) / fs
    freqs = rng.uniform(2, 40, n_sources)
    sources = np.stack([
        np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t))
        for f in freqs
    ]) * (1.0 / freqs)[:, None] * 60          # 1/f amplitude tilt

    src_pos = positions[rng.choice(len(positions), n_sources, replace=False)]
    dist = np.linalg.norm(positions[:, None] - src_pos[None], axis=-1)
    signal = np.exp(-(dist**2) / 0.25) @ sources
    signal += rng.standard_normal(signal.shape) * 2.0

    for _ in range(rng.integers(0, 3)):       # blinks: frontal, large, slow
        onset = rng.integers(0, max(n - int(0.4 * fs), 1))
        width = min(int(0.3 * fs), n - onset)
        signal[:5, onset:onset + width] += np.hanning(width) * rng.uniform(150, 400)
    return signal.astype(np.float64)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data/seed4/eeg_raw_data"))
    p.add_argument("--subjects", type=int, default=3)
    p.add_argument("--trials", type=int, default=24, help="must be 24 for the label table")
    p.add_argument("--seconds", type=float, default=40.0,
                   help="real clips are ~120 s; shorter keeps local tests fast")
    p.add_argument("--fs", type=float, default=200.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.seconds * args.fs < 800:
        raise SystemExit("Need at least 4 s (800 samples) for one window.")

    positions = montage_positions()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out) / "1"
    out.mkdir(parents=True, exist_ok=True)

    for subject in range(1, args.subjects + 1):
        payload = {
            f"syn_eeg{i+1}": make_trial(rng, positions, args.seconds, args.fs)
            for i in range(args.trials)
        }
        path = out / f"{subject}_20160101.mat"
        savemat(str(path), payload, do_compression=True)
        n = int(args.seconds * args.fs)
        print(f"wrote {path.name}  ({args.trials} trials x 62 x {n}, "
              f"{args.seconds:.0f}s @ {args.fs:g}Hz -> {n//800} windows/trial)")

    # Report the verdict from the actual value, not from an assumption.
    lo, hi = 60.0, 200.0
    if lo <= args.seconds <= hi:
        print(f"\n{args.seconds:.0f}s is inside FinalPrC-1's expected "
              f"{lo:.0f}-{hi:.0f}s range, so verify_sample_rate will pass.")
    else:
        print(f"\nNote: {args.seconds:.0f}s is OUTSIDE FinalPrC-1's expected "
              f"{lo:.0f}-{hi:.0f}s range, so verify_sample_rate will reject "
              f"these files.")
        print("Use --seconds 120 for a full-pipeline test, or set "
              "VERIFY_FS_AGAINST_DATA=False in FinalPrC-1.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
