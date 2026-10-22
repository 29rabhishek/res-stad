"""Safeguards that keep a long run from destroying itself (used by train_joint.fit).

A STAD run once diverged around step 41,000 (gradient norm 1e4 -> 1e15, noise loss 0.25 -> 1.4), kept
training on garbage for 12 hours and overwrote its only full checkpoint.  These pieces prevent a repeat:

    SpikeGuard          skip an optimizer step whose gradient norm is non-finite or a spike
    EMA                 exponential moving average of the weights (used for validation / best.pt / eval)
    Snapshots           rolling model snapshots every N steps, so a last good state always exists
    DivergenceMonitor   stop the run, and stop overwriting last.pt, when the training loss blows up
"""
import collections
import math
import os
import statistics
from contextlib import contextmanager
from pathlib import Path

import torch


class SpikeGuard:
    """skip(grad_norm) -> True when this step must not be applied.

    A step is skipped when the norm is not finite, or exceeds `factor` x the median of the last `window`
    accepted norms.  Skipped norms are not added to the history.  If more than `recalibrate` steps in a row
    are skipped the history is cleared, so a legitimate shift in gradient scale cannot freeze training."""

    def __init__(self, factor=10.0, window=200, warmup=100, recalibrate=25):
        self.factor, self.warmup, self.recalibrate = factor, warmup, recalibrate
        self.hist = collections.deque(maxlen=window)
        self.skipped = 0
        self.consecutive = 0

    def skip(self, gn):
        bad = not math.isfinite(gn)
        if not bad and self.factor and len(self.hist) >= self.warmup:
            bad = gn > self.factor * max(statistics.median(self.hist), 1e-8)
        if bad:
            self.skipped += 1
            self.consecutive += 1
            if self.consecutive > self.recalibrate:
                self.hist.clear()
                self.consecutive = 0
            return True
        self.consecutive = 0
        self.hist.append(gn)
        return False


class EMA:
    """Shadow copy of `params` updated as shadow <- d*shadow + (1-d)*param, with a warm-up on d."""

    def __init__(self, params, decay=0.999):
        self.params, self.decay, self.n = list(params), decay, 0
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        self.n += 1
        for s, p in zip(self.shadow, self.params):
            s.mul_(d).add_(p.detach(), alpha=1 - d)

    @contextmanager
    def swapped(self):
        """Temporarily put the EMA weights into the live parameters (validation, best.pt)."""
        backup = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, s in zip(self.params, self.shadow):
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backup):
                    p.copy_(b)

    def state_dict(self):
        return dict(shadow=[s.cpu() for s in self.shadow], n=self.n, decay=self.decay)

    def load_state_dict(self, sd):
        for s, v in zip(self.shadow, sd["shadow"]):
            s.copy_(v.to(s.device))
        self.n = sd["n"]


class Snapshots:
    """Every `every` steps write snap_<step>.pt (model + EMA, no optimizer) and keep only the newest `keep`."""

    def __init__(self, out, every=5000, keep=4):
        self.out, self.every, self.keep = Path(out), every, keep

    def maybe(self, gstep, make_blob):
        if not self.every or gstep % self.every:
            return None
        f = self.out / f"snap_{gstep:07d}.pt"
        tmp = Path(str(f) + ".tmp")
        torch.save(make_blob(), tmp)
        os.replace(tmp, f)
        for old in sorted(self.out.glob("snap_*.pt"))[:-self.keep]:
            old.unlink()
        return f


class DivergenceMonitor:
    """update(step, window_mean_loss) -> True when the run has diverged.

    After `warmup_steps` (short: a run can collapse within its first 1,000 steps), the reference is the lowest window loss seen so far.  Diverged = the loss stayed above
    `ratio` x that reference for `patience` consecutive windows.  `healthy` is False as soon as one window is above
    the limit, so callers can refuse to overwrite their last good checkpoint with a state that may be going bad."""

    def __init__(self, ratio=1.8, patience=3, warmup_steps=300):
        self.ratio, self.patience, self.warmup = ratio, patience, warmup_steps
        self.ref, self.bad, self.healthy = float("inf"), 0, True

    def update(self, step, loss):
        if not math.isfinite(loss):
            self.bad, self.healthy = self.bad + 1, False
            return self.bad >= self.patience
        if step < self.warmup:
            return False
        self.ref = min(self.ref, loss)
        if loss > self.ratio * self.ref:
            self.bad, self.healthy = self.bad + 1, False
        else:
            self.bad, self.healthy = 0, True
        return self.bad >= self.patience
