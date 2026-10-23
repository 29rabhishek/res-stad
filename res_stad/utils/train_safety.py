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
    """update(step, window_loss, window_grad_norm=None) -> True when the run has diverged.

    The reference is the MEDIAN of the healthy windows seen so far (never the minimum: a lucky 50-step window can be
    half the typical loss, and a healthy run was once stopped for exceeding 1.8x such a minimum).  A window is bad when
        loss > loss_ratio x median loss     or     grad_norm > gn_ratio x median grad norm.
    The grad-norm test is the early one: before the loss moves, a real collapse shows the gradient norm growing
    roughly 5x every 50 steps.  Only healthy windows enter the reference, so a collapse cannot become the baseline.
    Diverged = `patience` bad windows in a row.  `healthy` is False after any bad window, so callers can refuse to
    overwrite their last good checkpoint with a state that may be going bad."""

    def __init__(self, loss_ratio=2.0, gn_ratio=6.0, patience=3, warmup_steps=300, min_history=6, history=400):
        self.loss_ratio, self.gn_ratio, self.patience = loss_ratio, gn_ratio, patience
        self.warmup, self.min_history = warmup_steps, min_history
        self.losses = collections.deque(maxlen=history)
        self.gns = collections.deque(maxlen=history)
        self.bad, self.healthy, self.ref = 0, True, float("nan")

    def update(self, step, loss, grad_norm=None):
        if not math.isfinite(loss) or (grad_norm is not None and not math.isfinite(grad_norm)):
            self.bad, self.healthy = self.bad + 1, False
            return self.bad >= self.patience
        if step < self.warmup:
            return False
        bad = False
        if len(self.losses) >= self.min_history:
            self.ref = statistics.median(self.losses)
            bad = loss > self.loss_ratio * self.ref
            if grad_norm is not None and self.gns:
                bad = bad or grad_norm > self.gn_ratio * max(statistics.median(self.gns), 1e-8)
        if bad:
            self.bad, self.healthy = self.bad + 1, False
        else:
            self.bad, self.healthy = 0, True
            self.losses.append(loss)
            if grad_norm is not None:
                self.gns.append(grad_norm)
        return self.bad >= self.patience
