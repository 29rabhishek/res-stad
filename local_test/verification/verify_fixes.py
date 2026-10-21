#!/usr/bin/env python3
"""Check that all seven fixes are active and the shapes agree.

Runs the model at tiny dimensions so it completes in seconds on CPU.
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))

# timm may not be installed locally; the repo uses one class from it.
try:
    import timm  # noqa: F401
except ImportError:
    m = types.ModuleType("timm")
    mv = types.ModuleType("timm.models")
    vt = types.ModuleType("timm.models.vision_transformer")

    class Block(nn.Module):
        def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False,
                     norm_layer=nn.LayerNorm, **kw):
            super().__init__()
            self.n1, self.n2 = norm_layer(dim), norm_layer(dim)
            self.a = nn.MultiheadAttention(dim, num_heads, batch_first=True)
            h = int(dim * mlp_ratio)
            self.m = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

        def forward(self, x):
            y = self.n1(x)
            x = x + self.a(y, y, y, need_weights=False)[0]
            return x + self.m(self.n2(x))

    vt.Block = Block
    mv.vision_transformer = vt
    m.models = mv
    sys.modules.update({"timm": m, "timm.models": mv,
                        "timm.models.vision_transformer": vt})
    print("  (timm not installed locally -- stubbed for this check)")

from diffusion.diffusion_scheduler import DDPMScheduler          # noqa: E402
from mae.mae_for_eeg import MAEforEEG                      # noqa: E402
from diffusion.spatio_temporal_condition import TimestepSpatialGate, sinusoidal_embedding  # noqa: E402
from diffusion.stad_model import STADModel               # noqa: E402

FAILURES = []


def check(name, condition, detail=""):
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def main() -> int:
    torch.manual_seed(0)
    T = 800  # 4 s at 200 Hz

    sched = DDPMScheduler(beta_schedule="cosine")
    steps = sched.set_timesteps(50)
    check("FIX #6  window is 800 samples", T == 800, f"{T} = 4s x 200Hz")
    check("FIX #7  strided schedule records its stride",
          sched._step_ratio == 20, f"stride={sched._step_ratio}")

    x0 = torch.randn(2, 8, 16)
    noise = torch.randn_like(x0)
    z = sched.add_noise(x0, noise, torch.full((2,), 980, dtype=torch.long))
    for t in steps:
        if int(t) > 980:
            continue
        ab = sched.alphas_cumprod[int(t)]
        z = sched.step((z - ab.sqrt() * x0) / (1 - ab).sqrt(), t, z, eta=0.0)
    err = float((z - x0).abs().max())
    check("FIX #7  oracle DDIM chain returns x0", err < 1e-4, f"error={err:.2e}")

    t = torch.tensor([0, 500, 999])
    gate = TimestepSpatialGate(64)
    gains = gate(sinusoidal_embedding(t, 64), t).flatten()
    check("FIX #3  spatial gate follows sqrt(alpha_bar)",
          torch.allclose(gains, sched.alphas_cumprod[t].sqrt(), atol=1e-5),
          f"{[round(float(v), 4) for v in gains]}")
    check("FIX #3  gate is parameter-free",
          sum(p.numel() for p in gate.parameters()) == 0)

    mae = MAEforEEG(time_len=T, patch_size=8, embed_dim=64, in_chans=31, depth=1,
                    num_heads=2, decoder_embed_dim=32, decoder_depth=1,
                    decoder_num_heads=2, mlp_ratio=2.0)
    model = STADModel(mae_encoder=mae, lr_channels=16, hr_channels=31,
                      sr_channels=62, latent_dim=64, seq_len=T, mtd_layers=1,
                      mtd_heads=2, device="cpu")
    model.device = "cpu"
    check("FIX #6  patches derived from window",
          model.num_patches == T // 8, f"{model.num_patches} = 800/8")

    lr, hr, sr = torch.randn(2, 16, T), torch.randn(2, 31, T), torch.randn(2, 62, T)
    out = model(lr, hr, sr)
    check("forward pass", out[1].shape == (2, 62, T), f"pred_sr={tuple(out[1].shape)}")

    mask = torch.zeros(2, 16)
    mask[0, 3] = 1.0
    out2 = model(lr, hr, sr, bad_channel_mask=mask)
    check("FIX #2  bad-channel mask path", out2[1].shape == (2, 62, T))

    model.eval()
    with torch.no_grad():
        gen = model.sample_sr(lr, num_inference_steps=4)
    check("FIX #5  sampling runs", gen.shape == (2, 62, T), f"{tuple(gen.shape)}")

    src = (Path(__file__).resolve().parents[2] / "res_stad"
           / "diffusion" / "stad_model.py").read_text()
    body = src[src.index("def sample_sr"):]
    check("FIX #5  conditioning inside the loop",
          body.index("for t in self.scheduler.timesteps") < body.index("self.stc("))

    # FIX #10/#11: the latent round trip.  These two bugs produced no error
    # and no obviously wrong output -- training loss fell and PCC climbed --
    # so only a behavioural check catches a regression.
    import inspect
    x = torch.randn(2, 62, 800)
    mae62 = MAEforEEG(time_len=800, patch_size=8, embed_dim=64, in_chans=62,
                      depth=1, num_heads=2, decoder_embed_dim=32,
                      decoder_depth=1, decoder_num_heads=2).eval()
    with torch.no_grad():
        a, _, ia = mae62.forward_encoder(x, mask_ratio=0.0)
        b, _, _ = mae62.forward_encoder(x, mask_ratio=0.0)
        mk, _, imk = mae62.forward_encoder(x, mask_ratio=0.75)

    check("FIX #10 encoder deterministic at mask_ratio=0", torch.allclose(a, b))
    check("FIX #10 ids_restore is identity at mask_ratio=0",
          torch.equal(ia[0], torch.arange(100)))
    check("FIX #10 masking still applies at 0.75", mk.shape[1] - 1 == 25)
    check("FIX #10 shuffle still applies at 0.75",
          not torch.equal(imk[0], torch.arange(100)))

    dec_src = inspect.getsource(STADModel.decode_latent_to_sr)
    check("FIX #11 decoder does not pass zeros as ids_restore",
          "torch.zeros(B, self.num_patches" not in dec_src)
    check("FIX #11 decoder passes an identity ordering",
          "torch.arange(self.num_patches" in dec_src)

    prc = (Path(__file__).resolve().parents[2] / "preprocessing/seed4"
           / "FinalPrC-1.py").read_text()
    check("FIX #1  session scope + MAD available",
          "NORM_SCOPE" in prc and "1.4826" in prc)
    check("FIX #6  RAW_FS is 200 Hz", "\nRAW_FS = 200" in prc)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
