"""Check a .pt tree written by preprocessing/datasets/*_to_pt.py against the joint-training contract.

    python preprocessing/verify_pt_tree.py --root /path/to/pt_root [--per_dataset 12]

Hard failures (exit 1): shape/dtype/NaN violations, manifest/file mismatch, a subject in two
splits, mixed sampling rates or preprocessing configs, one dataset in the wrong split role.
Reported, not failed: bad-channel rate, soft-clip saturation, and a spectral check per dataset
(power above the low-pass, and the notch dip) so a wrong filter shows up as a number.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.signal import welch

KEYS = {"data", "channel_positions", "bad_mask", "norm_stats", "segment_id", "window_start", "extra", "metadata"}


def band(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return p[..., m].sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--per_dataset", type=int, default=12, help="files per dataset to open (0 = all)")
    ap.add_argument("--test_datasets", nargs="*", default=["srm"], help="datasets that must be test-only")
    a = ap.parse_args()
    root = Path(a.root)
    rows = json.loads((root / "manifest.json").read_text())
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    # ---- manifest-level contract
    need(len({r["fs"] for r in rows}) == 1, f"mixed fs: {sorted({r['fs'] for r in rows})}")
    need(len({r["common_hash"] for r in rows}) == 1, "mixed preprocessing configs")
    need(len({r["n_samples"] for r in rows}) == 1, f"mixed window lengths: {sorted({r['n_samples'] for r in rows})}")
    subj = defaultdict(set)
    for r in rows:
        subj[(r["dataset"], r["subject"])].add(r["split"])
    need(all(len(v) == 1 for v in subj.values()), "subject in more than one split")
    for d in a.test_datasets:
        need(all(r["split"] == "test" for r in rows if r["dataset"] == d), f"{d} must be test-only")
    for d in {r["dataset"] for r in rows} - set(a.test_datasets):
        need(all(r["split"] != "test" for r in rows if r["dataset"] == d), f"{d} has files in split=test")

    print(f"{len(rows)} files, {sum(r['n_windows'] for r in rows)} windows, fs={rows[0]['fs']}, T={rows[0]['n_samples']}")
    print(f"{'dataset':12s} {'split':5s} {'files':>5s} {'subj':>4s} {'windows':>8s} {'ch':>3s}")
    for d in sorted({r["dataset"] for r in rows}):
        for s in ("train", "val", "test"):
            rs = [r for r in rows if r["dataset"] == d and r["split"] == s]
            if rs:
                print(f"{d:12s} {s:5s} {len(rs):5d} {len({r['subject'] for r in rs}):4d} "
                      f"{sum(r['n_windows'] for r in rs):8d} {rs[0]['n_channels']:3d}")

    # ---- per-file contract + signal checks
    rng = random.Random(0)
    print(f"\n{'dataset':12s} {'files':>5s} {'bad%':>6s} {'|z|>3':>7s} {'|z|>5':>7s} {'>lpf+5':>9s} {'mains':>9s} {'<0.5Hz':>8s} {'std':>6s}")
    for d in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == d]
        if a.per_dataset and len(rs) > a.per_dataset:
            rs = rng.sample(rs, a.per_dataset)
        bad, g3, g5, hi, dip, lo, sd, n = [], [], [], [], [], [], [], 0
        for r in rs:
            b = torch.load(root / r["file"], map_location="cpu", weights_only=False)
            tag = r["file"]
            need(set(b) == KEYS, f"{tag}: keys {sorted(set(b) ^ KEYS)}")
            x = b["data"]
            n_, c, t = x.shape
            need((n_, c, t) == (r["n_windows"], r["n_channels"], r["n_samples"]), f"{tag}: shape != manifest")
            need(x.dtype == torch.float32, f"{tag}: data dtype {x.dtype}")
            need(bool(torch.isfinite(x).all()), f"{tag}: non-finite data")
            need(b["bad_mask"].dtype == torch.bool and tuple(b["bad_mask"].shape) == (n_, c), f"{tag}: bad_mask")
            need(tuple(b["norm_stats"].shape) == (n_, 2) and bool((b["norm_stats"][:, 1] > 0).all()), f"{tag}: norm_stats")
            need(len(b["segment_id"]) == n_ and len(b["window_start"]) == n_, f"{tag}: per-window arrays")
            pos = b["channel_positions"]
            need(tuple(pos.shape) == (c, 3) and bool(0.05 < pos.norm(dim=1).min()) and bool(pos.norm(dim=1).max() < 0.14),
                 f"{tag}: positions not in metres on a head ({pos.norm(dim=1).min():.3f}..{pos.norm(dim=1).max():.3f})")
            m = b["metadata"]
            need(len(m["channel_names"]) == c and m["fs"] == r["fs"] and m["split"] == r["split"], f"{tag}: metadata")
            xs = x.numpy()
            bad.append(b["bad_mask"].float().mean().item())
            g3.append((np.abs(xs) > 3).mean())
            g5.append((np.abs(xs) > 4.9).mean())                      # tanh-saturated region (a = 5)
            sd.append(float(xs.std()))
            k = min(n_, 40)
            lpf, nyq = m["prc1"]["lpf"], m["fs"] / 2
            f, p = welch(xs[:k], fs=m["fs"], nperseg=512, axis=-1)
            tot = band(f, p, 0, nyq + 1)
            hi.append(float((band(f, p, lpf + 5, nyq + 1) / tot).mean()))   # beyond the low-pass transition
            mains = m["prc1"]["notch"][0] if m["prc1"]["notch"] else 50.0
            dip.append(float((band(f, p, mains - 0.5, mains + 0.5) /
                              (0.5 * (band(f, p, mains - 6, mains - 4) + band(f, p, mains + 4, mains + 6)) + 1e-12)).mean()))
            lo.append(float((band(f, p, 0, 0.5) / tot).mean()))
            n += 1
        print(f"{d:12s} {n:5d} {100 * np.mean(bad):6.2f} {100 * np.mean(g3):6.2f}% {100 * np.mean(g5):6.2f}% "
              f"{np.mean(hi):9.2e} {np.mean(dip):9.3f} {np.mean(lo):8.1e} {np.mean(sd):6.2f}")
    print("\n>lpf+5: share of power above the low-pass transition (should be ~0).  mains: power at the dataset's notch "
          "frequency relative to the 4-6 Hz either side (about 1 or below = notched).")

    if errs:
        print(f"\n{len(errs)} CONTRACT VIOLATION(S):")
        for e in errs[:40]:
            print("  -", e)
        sys.exit(1)
    print("\ncontract OK")


if __name__ == "__main__":
    main()
