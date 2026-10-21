"""Invariants of the position-based joint pipeline (no data needed).

    python local_test/verification/verify_joint.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocessing" / "common"))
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

sys.exit(0 if ok else 1)
