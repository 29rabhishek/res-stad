"""Per-run logging shared by the MAE and STAD stages.

    log = RunLogger(out_dir, "stad", args, wandb_project="")
    log.info("...")                                   console + <out>/train.log
    log.metrics("train", step, loss=0.3, lr=1e-4)     <out>/metrics.jsonl  (+ wandb when enabled)
    log.metrics("val", step, **{"loss/deap": 0.4})

Files are opened in append mode, so a resumed run continues the same logs.
    train.log       human-readable, timestamped
    metrics.jsonl   one JSON object per line: {"kind", "step", "t", ...values}; read it with
                    pandas.read_json(path, lines=True) to plot curves
    runs.jsonl      one line per (re)start: time, git commit, torch version, device, full args
"""
import json
import logging
import subprocess
import sys
import time
from pathlib import Path


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


class RunLogger:
    def __init__(self, out, name, args=None, wandb_project="", run_name=None, resumed=False):
        self.out, self.name = Path(out), name
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.log = logging.getLogger(f"resstad.{name}.{self.out}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self.log.handlers.clear()
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(self.out / "train.log", mode="a")):
            h.setFormatter(fmt)
            self.log.addHandler(h)
        self._jsonl = open(self.out / "metrics.jsonl", "a", buffering=1)

        import torch
        rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), stage=name, resumed=resumed, git=_git_commit(),
                   torch=torch.__version__, cuda=torch.cuda.is_available(), args=args or {})
        with open(self.out / "runs.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

        self.wb = None
        if wandb_project:
            try:
                import wandb
                idf = self.out / "wandb_id.txt"
                rid = idf.read_text().strip() if idf.exists() else wandb.util.generate_id()
                idf.write_text(rid)
                self.wb = wandb.init(project=wandb_project, name=run_name or f"{name}-{self.out.name}", id=rid,
                                     resume="allow", config=args or {}, dir=str(self.out))
            except Exception as e:                       # logging must never kill a training run
                self.log.warning(f"wandb disabled: {type(e).__name__}: {e}")

    def info(self, msg):
        self.log.info(msg)

    def warn(self, msg):
        self.log.warning(msg)

    def metrics(self, kind, step, **kv):
        rec = dict(kind=kind, step=int(step), t=round(time.time() - self.t0, 1), **{k: _num(v) for k, v in kv.items()})
        self._jsonl.write(json.dumps(rec) + "\n")
        if self.wb is not None:
            try:
                self.wb.log({f"{kind}/{k}": v for k, v in rec.items() if k not in ("kind", "step", "t") and isinstance(v, float)},
                            step=int(step))
            except Exception as e:
                self.log.warning(f"wandb.log failed, disabling: {e}")
                self.wb = None

    def close(self):
        self._jsonl.close()
        if self.wb is not None:
            try:
                self.wb.finish()
            except Exception:
                pass
