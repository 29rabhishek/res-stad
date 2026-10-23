"""Checks for res_stad/utils/train_safety.py (no data needed, except the optional replay of a real diverged run).

    python local_test/verification/verify_train_safety.py [path/to/diverged/metrics.jsonl]
"""
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
from utils.train_safety import DivergenceMonitor, EMA, Snapshots, SpikeGuard

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


# SpikeGuard
g = SpikeGuard(factor=10, warmup=20)
for _ in range(50):
    g.skip(0.8 + 0.1 * torch.rand(()).item())
check("SpikeGuard accepts normal gradient norms", g.skipped == 0)
check("SpikeGuard skips a 1e4 spike", g.skip(1e4) and g.skip(float("inf")) and g.skip(float("nan")))
check("SpikeGuard accepts the next normal step", not g.skip(0.9))
g2 = SpikeGuard(factor=10, warmup=20, recalibrate=25)
for _ in range(30):
    g2.skip(1.0)
res = [g2.skip(500.0) for _ in range(40)]
check("SpikeGuard re-calibrates after a sustained shift instead of freezing", res[0] and not res[-1], f"(skipped {sum(res)} of 40)")

# EMA
w = torch.nn.Parameter(torch.zeros(3))
e = EMA([w], decay=0.9)
for _ in range(200):
    w.data.fill_(1.0)
    e.update()
check("EMA converges to the parameter", torch.allclose(e.shadow[0], torch.ones(3), atol=1e-3))
w.data.fill_(5.0)
with e.swapped():
    inside = w.detach().clone()
check("EMA.swapped uses the shadow and restores the live weights", torch.allclose(inside, e.shadow[0]) and torch.allclose(w.detach(), torch.full((3,), 5.0)))
e2 = EMA([torch.nn.Parameter(torch.zeros(3))]); e2.load_state_dict(e.state_dict())
check("EMA state round-trips", torch.equal(e2.shadow[0], e.shadow[0]) and e2.n == e.n)

# Snapshots
with tempfile.TemporaryDirectory() as d:
    s = Snapshots(d, every=100, keep=3)
    for step in range(1, 1001):
        s.maybe(step, lambda: {"x": torch.zeros(1)})
    names = sorted(p.name for p in Path(d).glob("snap_*.pt"))
    check("Snapshots keeps only the newest N", names == ["snap_0000800.pt", "snap_0000900.pt", "snap_0001000.pt"], str(names))

# DivergenceMonitor
rng = torch.Generator().manual_seed(0)
def noisy(base, n):                                 # healthy windows vary a lot (datasets differ in difficulty)
    return [base * (0.55 + 0.9 * torch.rand((), generator=rng).item()) for _ in range(n)]
m = DivergenceMonitor(warmup_steps=100)
healthy = [m.update(100 + 50 * i, l, 0.5) for i, l in enumerate(noisy(0.5, 200))]
check("monitor stays quiet on a noisy healthy run (windows from 0.55x to 1.45x of typical)", not any(healthy) and m.healthy)
m = DivergenceMonitor(warmup_steps=100)
for i, l in enumerate(noisy(0.5, 60)): m.update(100 + 50 * i, l, 0.5)
m.update(5000, 0.1, 0.3)                            # one very lucky window must not become the reference
check("one lucky low window does not trip the monitor afterwards", not any(m.update(5050 + 50 * i, 0.5, 0.5) for i in range(10)))
trip = [m.update(6000 + 50 * i, 1.6, 0.5) for i in range(3)]
check("loss test: 3 windows above 2x the median healthy loss trip it", trip == [False, False, True] and not m.healthy)
m = DivergenceMonitor(warmup_steps=100)
for i, l in enumerate(noisy(0.5, 60)): m.update(100 + 50 * i, l, 0.5)
trip = [m.update(6000 + 50 * i, 0.6, g) for i, g in enumerate([4.0, 5.0, 7.0])]
check("grad-norm test: 3 windows above 6x the median grad norm trip it before the loss moves", trip == [False, False, True])
check("monitor ignores the warm-up period", not DivergenceMonitor(warmup_steps=1000).update(10, 50.0, 500.0))

# Replay of the real runs (losses and grad norms are window means, exactly what the monitor sees in training)
logs = {"stad": ("first run, diverged ~step 41k", lambda s: 38000 < s < 45000),
        "stad_base": ("healthy; was wrongly stopped at 43,700 by the old monitor", None),
        "stad_ft": ("real instability onset ~27.7k", lambda s: 27500 < s < 29500),
        "stad_mfe_aux": ("collapsed ~1.1-1.3k", lambda s: 1100 < s < 1600),
        "stad_nomfe_aux": ("collapsed ~1.3-1.45k", lambda s: 1100 < s < 1700)}
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/bhallukah/s24013/joint_runs")
for name, (what, window) in logs.items():
    p = root / name / "metrics.jsonl"
    if not p.exists():
        continue
    rec = [json.loads(l) for l in open(p) if '"kind": "train"' in l]
    mon, stop = DivergenceMonitor(), None
    for r in rec:
        if mon.update(r["step"], r["loss"], r["grad_norm"]):
            stop = r["step"]; break
    good = (stop is None) if window is None else (stop is not None and window(stop))
    check(f"replay {name} ({what})", good, f"-> stops at {stop}")
sys.exit(0 if ok else 1)
