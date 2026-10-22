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
m = DivergenceMonitor(ratio=1.8, patience=3, warmup_steps=100)
healthy = [m.update(s, 0.5 + 0.03 * (s % 3)) for s in range(0, 2000, 50)]
check("monitor stays quiet on a healthy loss", not any(healthy) and m.healthy)
trip = [m.update(2000 + 50 * i, 1.4) for i in range(3)]
check("monitor trips after 3 windows above 1.8x the best loss", trip == [False, False, True] and not m.healthy)
early = DivergenceMonitor()                      # the real MFE-run failure: healthy, then collapsed long before step 3,000
trips = [early.update(s, 0.5) for s in range(50, 800, 50)] + [early.update(s, 2.0) for s in range(800, 1100, 50)]
check("monitor catches a collapse that happens before step 3,000", any(trips) and trips.index(True) < 18, f"(tripped at window {trips.index(True) if any(trips) else None})")
m2 = DivergenceMonitor(warmup_steps=1000)
check("monitor ignores the warm-up period", not m2.update(10, 50.0))

# Replay of the real failure
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/bhallukah/s24013/joint_runs/stad/metrics.jsonl")
if p.exists():
    rec = [json.loads(l) for l in open(p) if '"kind": "train"' in l]
    mon, stopped = DivergenceMonitor(), None
    for r in rec:
        if mon.update(r["step"], r["loss"]):
            stopped = r["step"]
            break
    last = rec[-1]["step"]
    check("replay of the real diverged run: the monitor would have stopped it", stopped is not None and stopped < 45000,
          f"(stopped at step {stopped}; the run was only stopped by hand at step {last})")
else:
    print("(replay skipped: no metrics file)")
sys.exit(0 if ok else 1)
