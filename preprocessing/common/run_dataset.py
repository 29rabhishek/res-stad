"""Shared command line + parallel driver for the per-dataset PrC-1 -> .pt scripts.

A dataset script only says WHERE its recordings are and HOW to read one:

    from run_dataset import Recording, Loaded, run          # import this first: it pins BLAS threads

    def discover(src):  -> [Recording(subject, name, path, meta), ...]
    def load(rec):      -> Loaded(segments, fs, ch_names, segment_labels=None)

    run("physionet", discover, load, notch=(), default_src=..., role="train")

Everything else (splits, filtering, repair, normalisation, writing, manifest, logging,
workers, --limit smoke tests) is identical for every dataset on purpose.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker: many recordings run in parallel

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_writer
import splits as splits_mod
from channel_positions import channel_positions
from prc1_core import PrC1Config, process_recording

REPO = Path(__file__).resolve().parents[2]
SPLIT_DIR = REPO / "preprocessing" / "splits"


@dataclass
class Recording:
    subject: str
    name: str
    path: Path
    meta: dict = field(default_factory=dict)


@dataclass
class Loaded:
    segments: list                  # [(C, T_i) float array in microvolts]
    fs: float
    ch_names: list
    segment_labels: list = None     # optional, one value per segment -> per-window extra['label']


def _logger(out, dataset):
    log = logging.getLogger(f"prc1.{dataset}")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    d = Path(out) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler(d / f"{dataset}.log")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def _work(job):
    """Runs in a worker process; never logs, returns a result dict."""
    rec, split, ctx = job["rec"], job["split"], job["ctx"]
    res = dict(subject=rec.subject, recording=rec.name, split=split, status="fail", msg="", row=None)
    try:
        cfg = ctx["cfg"]
        f = pt_writer.out_path(ctx["out"], split, ctx["dataset"], rec.subject, rec.name)
        if f.exists() and not ctx["overwrite"]:
            res.update(status="exists", row=pt_writer.row_from_existing(ctx["out"], f, cfg))
            return res
        ld = ctx["load"](rec)
        pos = channel_positions(ld.ch_names)
        r = process_recording(ld.segments, ld.fs, ld.ch_names, pos, cfg)
        extra = None
        if ld.segment_labels is not None:
            extra = {"label": np.asarray(ld.segment_labels)[r.segment_id]}
        row = pt_writer.write_recording(ctx["out"], split, ctx["dataset"], rec.subject, rec.name, r, pos,
                                        ld.ch_names, cfg, int(round(ld.fs)), rec.path, extra)
        res.update(status="ok", row=row, msg=(f"{r.info['n_windows']} win, {len(ld.ch_names)} ch, "
                                              f"bad {r.info['bad_window_channel_frac']:.3f}, "
                                              f"noisy blocks {r.info['n_noisy_blocks']}/{r.info['n_blocks']}, "
                                              f"clip {r.info['clip_frac']:.4f}"))
    except Exception as e:
        res.update(status="fail", msg=f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    return res


def run(dataset, discover, load, notch, default_src, role="train", val_frac=0.1, argv=None):
    """role='train': seeded subject split into train/val.  role='test': every subject goes to test."""
    ap = argparse.ArgumentParser(description=f"PrC-1 -> .pt for {dataset}")
    ap.add_argument("--src", default=str(default_src))
    ap.add_argument("--out", required=True, help="root of the shared .pt tree")
    ap.add_argument("--split_file", default=str(SPLIT_DIR / f"{dataset}.json"))
    ap.add_argument("--val_frac", type=float, default=val_frac)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N recordings (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    cfg = PrC1Config(notch=tuple(notch))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = _logger(out, dataset)
    log.info(f"args: {vars(a)}")
    log.info(f"PrC-1 config: {cfg.to_dict()}")

    found = sorted(discover(Path(a.src)), key=lambda r: (r.subject, r.name))
    recs = [r for r in found if Path(r.path).exists()]          # a dangling symlink (e.g. git-annex content never fetched) exists() == False
    if len(recs) < len(found):
        gone = sorted({r.subject for r in found} - {r.subject for r in recs})
        log.warning(f"skipping {len(found) - len(recs)} recording(s) whose file is missing or a dangling link "
                    f"(git-annex content not downloaded?); subjects with NO usable file: {gone}")
    subjects = sorted({r.subject for r in recs})
    log.info(f"{len(recs)} recording(s), {len(subjects)} subject(s) under {a.src}")
    if not recs:
        raise SystemExit("nothing found")

    if role == "test":
        make = lambda: dict(seed=None, note="held-out dataset: every subject is test", **splits_mod.all_to("test", subjects))
    else:
        make = lambda: dict(seed=a.seed, **splits_mod.random_split(subjects, a.val_frac, 0.0, a.seed))
    split_of, spec = splits_mod.load_or_make(a.split_file, dataset, subjects, make)
    log.info("split: " + ", ".join(f"{s}={len(spec.get(s, []))} subj" for s in splits_mod.SPLITS))

    jobs_recs = recs[:a.limit] if a.limit else recs
    ctx = dict(cfg=cfg, out=str(out), dataset=dataset, load=load, overwrite=a.overwrite)
    jobs = [dict(rec=r, split=split_of[r.subject], ctx=ctx) for r in jobs_recs]

    t0 = time.time()
    if a.workers > 1:
        ex = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork"))
        results = ex.map(_work, jobs)
    else:
        results = map(_work, jobs)
    rows, n_fail = [], 0
    for i, r in enumerate(results, 1):
        tag = f"[{i}/{len(jobs)}] {r['split']:5s} {r['subject']} {r['recording']}"
        if r["status"] == "fail":
            n_fail += 1
            log.error(f"FAIL {tag}: {r['msg']}")
        else:
            rows.append(r["row"])
            log.info(f"{r['status'].upper():6s} {tag} {r['msg']}")

    # With --limit, keep rows already on disk from earlier runs for the other recordings.
    if a.limit:
        old_f = out / "manifests" / f"{dataset}.json"
        if old_f.exists():
            have = {r["file"] for r in rows}
            rows += [r for r in json.loads(old_f.read_text()) if r["file"] not in have]
    pt_writer.write_dataset_manifest(out, dataset, rows)
    merged = pt_writer.merge_manifests(out)
    for s in splits_mod.SPLITS:
        rs = [r for r in rows if r["split"] == s]
        log.info(f"  {s}: {len(rs)} files, {len({r['subject'] for r in rs})} subjects, "
                 f"{sum(r['n_windows'] for r in rs)} windows")
    log.info(f"done in {time.time() - t0:.0f}s; merged manifest has {len(merged)} files")
    if n_fail:
        log.warning(f"{n_fail} recording(s) failed")
        sys.exit(1)
