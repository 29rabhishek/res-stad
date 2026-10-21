"""Write one PrC-1 recording as one .pt file, and keep the shared manifest honest.

Tree (the same one res_stad/dataset/pt_joint_data.py reads):

    <out>/{train,val,test}/<dataset>/<dataset>_<subject>_<recording>.pt
    <out>/manifests/<dataset>.json     one per dataset (written by that dataset's script)
    <out>/manifest.json                merged by merge_manifests(); what the loader reads

Keys of one .pt (n windows, C channels, T samples):
    data              float32 (n, C, T)   normalised, soft-clipped PrC-1 windows
    channel_positions float32 (C, 3)      metres, standard_1005 by name
    bad_mask          bool    (n, C)      channel was interpolated, not recorded
    norm_stats        float64 (n, 2)      [mu, sigma] in uV, for prc1_core.invert()
    segment_id        int32   (n,)        trial / segment inside the recording
    window_start      int64   (n,)        first sample of the window inside its segment, at fs
    extra             dict of (n,) arrays optional per-window labels (e.g. emotion)
    metadata          dict    dataset, subject, recording, split, fs, channel_names, source, prc1 config
"""
import json
import re
from pathlib import Path

import numpy as np
import torch


def safe(s):
    return re.sub(r"[^A-Za-z0-9]+", "-", str(s)).strip("-")


def out_path(out_root, split, dataset, subject, recording):
    return Path(out_root) / split / dataset / f"{dataset}_{safe(subject)}_{safe(recording)}.pt"


def write_recording(out_root, split, dataset, subject, recording, res, positions, ch_names,
                    cfg, fs_in, source, extra=None):
    """-> manifest row."""
    f = out_path(out_root, split, dataset, subject, recording)
    f.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "data": torch.from_numpy(np.ascontiguousarray(res.windows)),
        "channel_positions": torch.from_numpy(np.asarray(positions, np.float32)),
        "bad_mask": torch.from_numpy(res.bad),
        "norm_stats": torch.from_numpy(res.stats),
        "segment_id": torch.from_numpy(res.segment_id),
        "window_start": torch.from_numpy(res.start),
        "extra": {k: torch.as_tensor(v) for k, v in (extra or {}).items()},
        "metadata": dict(dataset=dataset, subject=str(subject), recording=str(recording), split=split,
                         fs=cfg.fs_out, fs_in=fs_in, window_sec=cfg.window_sec,
                         channel_names=list(ch_names), source=str(source),
                         prc1=cfg.to_dict(), info=res.info),
    }
    torch.save(blob, f)
    n, c, t = res.windows.shape
    return dict(file=str(f.relative_to(out_root)), dataset=dataset, subject=str(subject),
                recording=str(recording), split=split, n_windows=int(n), n_channels=int(c),
                n_samples=int(t), fs=cfg.fs_out, fs_in=fs_in, common_hash=cfg.common_hash(),
                bad_frac=float(res.bad.mean()))


def row_from_existing(out_root, f, cfg):
    """Manifest row for a file written by an earlier run (so --resume does not redo it)."""
    b = torch.load(f, map_location="cpu", weights_only=False)
    m = b["metadata"]
    n, c, t = b["data"].shape
    return dict(file=str(Path(f).relative_to(out_root)), dataset=m["dataset"], subject=m["subject"],
                recording=m["recording"], split=m["split"], n_windows=int(n), n_channels=int(c),
                n_samples=int(t), fs=m["fs"], fs_in=m["fs_in"], common_hash=m["prc1"]["common_hash"],
                bad_frac=float(b["bad_mask"].float().mean()))


def write_dataset_manifest(out_root, dataset, rows):
    d = Path(out_root) / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{dataset}.json").write_text(json.dumps(sorted(rows, key=lambda r: r["file"]), indent=1))


def merge_manifests(out_root):
    """Concatenate manifests/*.json into manifest.json after checking the contract:
    no subject in two splits, and every dataset preprocessed with the same common config."""
    out_root = Path(out_root)
    rows = []
    for p in sorted((out_root / "manifests").glob("*.json")):
        rows += json.loads(p.read_text())
    subj = {}
    for r in rows:
        subj.setdefault((r["dataset"], r["subject"]), set()).add(r["split"])
    leaks = [k for k, v in subj.items() if len(v) > 1]
    assert not leaks, f"subject appears in more than one split: {leaks}"
    hashes = {r["common_hash"] for r in rows}
    assert len(hashes) <= 1, f"datasets were preprocessed with different configs: {sorted(hashes)}"
    assert {r["fs"] for r in rows} <= {rows[0]["fs"]} if rows else True, "mixed sampling rates"
    (out_root / "manifest.json").write_text(json.dumps(rows, indent=1))
    return rows
