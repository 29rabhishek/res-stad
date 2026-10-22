"""Res-STAD for joint multi-dataset training (positions, not channel indices).

    x_SR = IDW(x_LR) + dx
dx is a latent diffusion over per-(channel, patch) MAE tokens of the TARGET
montage, conditioned on the observed channels by PositionSTC.  Nothing here
depends on a montage: C, K and the dataset can change from batch to batch.
Compare diffusion/stad_model.py (single fixed montage).

Batch keys come from dataset.pt_joint_data: sr, lr, pos, lr_pos, lr_bad, valid.
"""
import torch
import torch.nn as nn

from anchors.idw_pos import idw
from diffusion.diffusion_scheduler import DDPMScheduler
from diffusion.pos_denoiser import PosDenoiser
from diffusion.stc_pos import PositionSTC


class JointSTAD(nn.Module):
    X0_CLIP_SIGMA = 10.0

    def __init__(self, mae, patch_size=16, dim=256, stc_layers=4, den_layers=6, heads=8,
                 diffusion_steps=1000, schedule="cosine", latent_scale=1.0,
                 harmonics="graph", idw_k=4):
        super().__init__()
        self.mae = mae.eval()
        for p in self.mae.parameters():
            p.requires_grad_(False)
        self.idw_k = idw_k
        self.register_buffer("latent_scale", torch.tensor(float(latent_scale)))
        self.stc = PositionSTC(dim, patch_size, stc_layers, heads, harmonics=harmonics)
        self.den = PosDenoiser(mae.latent_dim, dim, den_layers, heads)
        self.scheduler = DDPMScheduler(diffusion_steps, beta_schedule=schedule,
                                       beta_start=1e-4, beta_end=0.02)
        self._sync()

    def train(self, mode=True):
        super().train(mode)
        self.mae.eval()                      # MAE stays frozen
        return self

    def _sync(self):
        self.scheduler.clip_x0 = self.X0_CLIP_SIGMA * float(self.latent_scale)

    def load_state_dict(self, sd, strict=True, assign=False):
        out = super().load_state_dict(sd, strict=strict, assign=assign)
        self._sync()
        return out

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("mae.")]

    # -- helpers --------------------------------------------------------------
    def anchor(self, b):
        return idw(b["lr"], b["lr_pos"], b["pos"], self.idw_k)

    def encode(self, residual, pos):
        return self.mae.encode_latent(residual, pos) * self.latent_scale

    def decode(self, z, pos, T):
        return self.mae.decode_latent(z / self.latent_scale, pos, T)

    def _x0(self, zt, eps, t):
        ab = self.scheduler.alphas_cumprod.to(zt.device)[t].view(-1, 1, 1).clamp(1e-4, 1.0)
        x0 = (zt - (1 - ab).sqrt() * eps) / (ab.sqrt() + 1e-8)
        c = self.X0_CLIP_SIGMA * float(self.latent_scale)
        return torch.nan_to_num(x0, nan=0.0, posinf=c, neginf=-c).clamp(-c, c)

    # -- training ---------------------------------------------------------------
    def forward(self, b, return_t=False):
        """-> noise-prediction loss and the decoded SR (signal space) for auxiliary losses
        (plus the sampled timesteps when return_t, so a loss can be restricted to low-noise samples)."""
        sr, pos = b["sr"], b["pos"]
        base = self.anchor(b)
        z0 = self.encode(sr - base, pos)
        t = torch.randint(0, self.scheduler.num_train_timesteps, (sr.shape[0],), device=sr.device)
        noise = torch.randn_like(z0)
        zt = self.scheduler.add_noise(z0, noise, t)
        cond, pooled = self.stc(b["lr"], b["lr_pos"], t, b["lr_bad"])
        eps = self.den(zt, pos, t, cond, pooled)
        loss = nn.functional.mse_loss(eps, noise)
        with torch.amp.autocast(device_type=sr.device.type, enabled=False):
            pred = self.decode(self._x0(zt, eps, t).float(), pos, sr.shape[-1]) + base
        pred = torch.nan_to_num(pred, nan=0.0, posinf=1e3, neginf=-1e3)
        return (loss, pred, t) if return_t else (loss, pred)

    # -- inference ----------------------------------------------------------------
    @torch.no_grad()
    def sample(self, b, steps=50, eta=0.0, oneshot_t=None, n_samples=1):
        """Full DDIM chain (default) or, with oneshot_t, single-step x0 at that timestep."""
        pos, T, B = b["pos"], b["sr"].shape[-1], b["sr"].shape[0]
        base, dev = self.anchor(b), b["sr"].device
        n_tok = pos.shape[1] * (T // self.stc.P)
        acc = 0
        for _ in range(n_samples):
            z = torch.randn(B, n_tok, self.mae.latent_dim, device=dev)
            if oneshot_t is not None:
                t = torch.full((B,), oneshot_t, device=dev, dtype=torch.long)
                cond, pooled = self.stc(b["lr"], b["lr_pos"], t, b["lr_bad"])
                z = self._x0(z, self.den(z, pos, t, cond, pooled), t)
            else:
                self.scheduler.set_timesteps(steps)
                for ts in self.scheduler.timesteps:
                    t = ts.repeat(B).to(dev).long()
                    cond, pooled = self.stc(b["lr"], b["lr_pos"], t, b["lr_bad"])
                    z = self.scheduler.step(self.den(z, pos, t, cond, pooled), ts, z, eta=eta, ddim=True)
            acc = acc + self.decode(z, pos, T)
        return acc / n_samples + base
