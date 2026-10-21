"""Position-aware latent denoiser.

Tokens are the per-(channel, patch) MAE latents of the TARGET montage.  Each token
carries its electrode's (x, y, z) and patch index, so the denoiser is queried by
position and the number of output channels is free.  Every block self-attends over
all target tokens and cross-attends to the STC tokens built from the observed
channels; the diffusion timestep modulates the blocks through adaptive LayerNorm.
"""
import torch
import torch.nn as nn

from diffusion.pos_encoding import FourierPos, sincos_time
from diffusion.spatio_temporal_condition import sinusoidal_embedding


class _Block(nn.Module):
    def __init__(self, D, heads, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(D, elementwise_affine=False) for _ in range(3))
        self.sa = nn.MultiheadAttention(D, heads, dropout=dropout, batch_first=True)
        self.ca = nn.MultiheadAttention(D, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.mod = nn.Linear(D, 9 * D)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, h, cond, t):
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = self.mod(t).unsqueeze(1).chunk(9, -1)
        a = self.n1(h) * (1 + s1) + b1
        h = h + g1 * self.sa(a, a, a, need_weights=False)[0]
        a = self.n2(h) * (1 + s2) + b2
        h = h + g2 * self.ca(a, cond, cond, need_weights=False)[0]
        a = self.n3(h) * (1 + s3) + b3
        return h + g3 * self.ff(a)


class PosDenoiser(nn.Module):
    def __init__(self, latent_dim=32, dim=256, depth=6, heads=8, dropout=0.0):
        super().__init__()
        self.D = dim
        self.inp = nn.Linear(latent_dim, dim)
        self.fourier = FourierPos(dim)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pool = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(_Block(dim, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, latent_dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, zt, pos, t_steps, cond_tokens, cond_pooled):
        """zt (B,C*N,Dz), pos (B,C,3) target positions -> predicted noise (B,C*N,Dz)"""
        B, C, _ = pos.shape
        N = zt.shape[1] // C
        h = self.inp(zt) + (self.fourier(pos)[:, :, None]
                            + sincos_time(N, self.D, zt.device)[None, None]).reshape(B, C * N, self.D)
        t = self.t_mlp(sinusoidal_embedding(t_steps, self.D)) + self.pool(cond_pooled)
        for blk in self.blocks:
            h = blk(h, cond_tokens, t)
        return self.out(self.norm(h))
