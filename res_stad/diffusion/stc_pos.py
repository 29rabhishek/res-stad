"""Position-based spatio-temporal conditioning (STC) for joint multi-dataset training.

Same recipe as spatio_temporal_condition.SpatioTemporalConditionModule, but no
parameter or buffer depends on the montage:
  * channels are identified by (x, y, z) -> FourierPos + graph/spherical harmonics
  * the temporal conv is applied per channel with shared weights (channels are
    treated as batch), instead of a Conv1d whose in_channels is the channel count
  * the time table is fixed sin/cos, so only K (observed channels) and T may vary
"""
import torch
import torch.nn as nn

from diffusion.pos_encoding import FourierPos, UniversalHarmonics, spherical_harmonics, sincos_time
from diffusion.spatio_temporal_condition import TimestepSpatialGate, sinusoidal_embedding


class PositionSTC(nn.Module):
    def __init__(self, embed_dim=256, patch_size=16, n_layers=4, n_heads=8, dropout=0.1,
                 harmonics="graph", n_harmonics=16):
        super().__init__()
        self.D, self.P = embed_dim, patch_size
        self.harm_kind = harmonics
        if harmonics == "graph":
            self.harm = UniversalHarmonics(k=n_harmonics)
            k = self.harm.k
        else:
            self.harm, k = None, 8
        self.harm_proj = nn.Linear(k, embed_dim)
        self.fourier = FourierPos(embed_dim)
        self.patch_embed = nn.Linear(patch_size, embed_dim)
        self.conv = nn.Conv1d(1, embed_dim, 5, padding=2)       # shared across channels
        self.time_mlp = nn.Sequential(nn.Linear(embed_dim, 4 * embed_dim), nn.SiLU(),
                                      nn.Linear(4 * embed_dim, embed_dim))
        self.gate = TimestepSpatialGate(embed_dim)
        self.missing_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(embed_dim, n_heads, 4 * embed_dim, dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

    def spatial(self, pos):
        h = self.harm(pos) if self.harm is not None else spherical_harmonics(pos)
        return self.harm_proj(h)                                # (B, K, D)

    def forward(self, x, pos, t_steps, bad_mask=None):
        """x (B,K,T), pos (B,K,3), t_steps (B,), bad_mask (B,K) -> tokens (B,K*N,D), pooled (B,D)"""
        B, K, T = x.shape
        N = T // self.P
        x = x[..., :N * self.P]
        tok = self.patch_embed(x.reshape(B, K, N, self.P))
        ctx = self.conv(x.reshape(B * K, 1, N * self.P))                       # (BK, D, T)
        ctx = ctx.reshape(B, K, self.D, N, self.P).mean(-1).permute(0, 1, 3, 2)  # (B,K,N,D)
        ts = sinusoidal_embedding(t_steps, self.D)
        alpha = self.gate(ts, t_steps)                                          # (B,1,1,1)
        f = (tok + ctx + sincos_time(N, self.D, x.device)[None, None]
             + self.fourier(pos)[:, :, None] + alpha * self.spatial(pos)[:, :, None]
             + self.time_mlp(ts)[:, None, None])
        if bad_mask is not None:
            keep = (1.0 - bad_mask.to(f.dtype))[:, :, None, None]
            f = f * keep + self.missing_token * (1.0 - keep)
        out = self.norm(self.transformer(f.reshape(B, K * N, self.D)))
        return out, out.mean(1)
