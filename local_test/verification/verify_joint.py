"""Invariants of the position-based joint pipeline (no data needed).

    python local_test/verification/verify_joint.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocessing" / "common"))
from anchors.baselines import SplineBaseline, nearest_electrode
from anchors.idw_pos import idw
from channel_positions import channel_positions
from diffusion.pos_encoding import POS_SCALE, UniversalHarmonics, spherical_harmonics
from diffusion.stad_joint import JointSTAD
from mae.mae_pos import PosMAE

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


torch.manual_seed(0)
big = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Cz", "Pz"]
small = ["Fp1", "C3", "Cz", "O2"]
pb = torch.from_numpy(channel_positions(big))[None] / POS_SCALE
ps = torch.from_numpy(channel_positions(small))[None] / POS_SCALE

# 1. an electrode gets the same harmonic row whichever montage it appears in
h = UniversalHarmonics(k=8)
hb, hs = h(pb), h(ps)
d = (hb[0, [big.index(n) for n in small]] - hs[0]).abs().max().item()
check("graph harmonics identical for the same electrode across montages", d < 1e-5, f"(max diff {d:.2e})")
check("spherical harmonics shape", spherical_harmonics(pb).shape == (1, 12, 8))

# 2. IDW reproduces observed channels and handles any (K, C)
x = torch.randn(1, 12, 64)
idx = torch.tensor([0, 3, 7, 10])
a = idw(x[:, idx], pb[:, idx], pb)
check("IDW returns observed values at observed electrodes", torch.allclose(a[:, idx], x[:, idx], atol=1e-3),
      f"(max err {(a[:, idx] - x[:, idx]).abs().max():.1e})")

# 3. the model runs on two different montages with the SAME weights
mae = PosMAE(patch_size=16, embed_dim=32, depth=1, heads=4, dec_dim=32, dec_depth=1, dec_heads=4, latent_dim=8)
m = JointSTAD(mae, patch_size=16, dim=32, stc_layers=1, den_layers=1, heads=4)
for pos, names in ((pb, big), (ps, small)):
    C, K = len(names), max(2, len(names) // 2)
    sr = torch.randn(2, C, 128)
    li = torch.arange(K)[None].expand(2, -1)
    b = dict(sr=sr, lr=sr[:, :K], lr_idx=li, pos=pos.expand(2, -1, -1), lr_pos=pos[:, :K].expand(2, -1, -1),
             lr_bad=torch.zeros(2, K), valid=torch.ones(2, C))
    loss, pred = m(b)
    out = m.sample(b, steps=2)
    check(f"JointSTAD forward/sample on C={C}, K={K}", pred.shape == sr.shape and out.shape == sr.shape
          and torch.isfinite(loss) and torch.isfinite(out).all())

# 4. classical baselines used by `train_joint.py eval`
x = torch.randn(1, 12, 64)
idx = torch.tensor([0, 2, 4, 6, 8, 10])
ne = nearest_electrode(x[:, idx], pb[:, idx], pb)
check("nearest electrode returns observed values at observed electrodes", torch.equal(ne[:, idx], x[:, idx]))

pm = channel_positions(big)
sb = dict(lr=x[:, idx], lr_idx=idx[None], pos=pb, lr_pos=pb[:, idx], dataset_id=torch.tensor([0]))
sp = SplineBaseline()(sb)
check("spline keeps observed channels", torch.allclose(sp[:, idx], x[:, idx]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocessing" / "common"))
from prc1_core import Interpolator
full = torch.zeros(12, 64); full[idx] = x[0, idx]
bad = torch.ones(12, dtype=torch.bool); bad[idx] = False
direct = torch.from_numpy(Interpolator([f"c{i}" for i in range(12)], pm, 256.0)(full.double().numpy(), bad.numpy()))
err = (direct.float() - sp[0]).abs().max().item()
check("cached-matrix spline equals a direct MNE interpolation", err < 1e-4, f"(max diff {err:.1e})")
spl = SplineBaseline(); spl(sb); n1 = len(spl._cache); spl(sb); n2 = len(spl._cache)
check("spline weight matrix is computed once per montage and observed set", n1 == 1 and n2 == 1, f"(cache entries {n1} -> {n2})")

pmt = torch.from_numpy(pm)
f = (10 * pmt[:, 2] + 5 * pmt[:, 0])[None, :, None] * torch.sin(torch.linspace(0, 6, 64))[None, None]   # smooth over the scalp
sbf = dict(sb, lr=f[:, idx])
miss = [i for i in range(12) if i not in idx.tolist()]
e_sp = (SplineBaseline()(sbf)[:, miss] - f[:, miss]).pow(2).mean().item()
e_ne = (nearest_electrode(f[:, idx], pb[:, idx], pb)[:, miss] - f[:, miss]).pow(2).mean().item()
check("on a smooth scalp field the spline beats nearest-electrode", e_sp < e_ne, f"(mse {e_sp:.3f} vs {e_ne:.3f})")

# 5. metric definitions used by the evaluation
from train_joint import score
truth = torch.zeros(1, 2, 100); truth[0, :, 0] = 2.0; truth[0, :, 1:] = 0.5 * torch.sin(torch.arange(99.0))[None]
hidden = dict(sr=truth, valid=torch.ones(1, 2), lr_idx=torch.tensor([[0]]))
pred = truth + 0.1                                                  # constant error 0.1 -> MSE 0.01, peak 2 -> 26.02 dB
sc = score(pred, hidden)
check("score() scores only HIDDEN channels (channel 0 is observed)", int(sc[2]) == 1)
check("PSNR = 10 log10(peak^2 / MSE)", abs(sc[3].item() - 10 * torch.log10(torch.tensor(4.0 / 0.01)).item()) < 1e-3,
      f"({sc[3].item():.2f} dB vs 26.02)")
check("PSNR rises as the error falls", score(truth + 0.01, hidden)[3] > score(truth + 0.1, hidden)[3])

sys.exit(0 if ok else 1)
