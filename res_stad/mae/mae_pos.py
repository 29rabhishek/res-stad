"""Channel-agnostic masked autoencoder for joint multi-dataset training.

One token per (channel, time-patch).  A token knows WHERE it is only through the
electrode's (x, y, z) and its patch index, so the same weights serve any
montage.  Sequence order is channel-major: token = c * N + n.

Pretraining masks random tokens or whole channels (the dropout patterns that
matter for spatial super-resolution).  A linear bottleneck (embed_dim ->
latent_dim) sits between encoder and decoder, so `encode_latent` yields the
compact per-token latent the diffusion model works on and `decode_latent`
inverts it.
"""
import torch
import torch.nn as nn

from diffusion.pos_encoding import FourierPos, sincos_time


def _stack(dim, depth, heads):
    layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, batch_first=True,
                                       activation="gelu", norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class PosMAE(nn.Module):
    def __init__(self, patch_size=16, embed_dim=256, depth=6, heads=8,
                 dec_dim=192, dec_depth=3, dec_heads=6, latent_dim=32):
        super().__init__()
        self.P, self.D, self.Dd, self.latent_dim = patch_size, embed_dim, dec_dim, latent_dim
        self.patch_embed = nn.Linear(patch_size, embed_dim)
        self.pos_enc = FourierPos(embed_dim)
        self.encoder = _stack(embed_dim, depth, heads)
        self.enc_norm = nn.LayerNorm(embed_dim)
        self.to_latent = nn.Linear(embed_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, dec_dim)
        self.dec_pos = FourierPos(dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.decoder = _stack(dec_dim, dec_depth, dec_heads)
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, patch_size)
        nn.init.normal_(self.mask_token, std=0.02)

    # -- tokenisation -------------------------------------------------------
    def patchify(self, x):                                    # (B,C,T) -> (B,C*N,P)
        B, C, T = x.shape
        N = T // self.P
        return x[..., :N * self.P].reshape(B, C * N, self.P), N

    def unpatchify(self, tok, C):                             # (B,C*N,P) -> (B,C,T)
        B = tok.shape[0]
        return tok.reshape(B, C, -1)

    def _pos_tokens(self, pos, N, dim, enc):
        B, C, _ = pos.shape
        sp = enc(pos)[:, :, None].expand(B, C, N, dim)
        tm = sincos_time(N, dim, pos.device)[None, None].expand(B, C, N, dim)
        return (sp + tm).reshape(B, C * N, dim)

    # -- encoder / decoder --------------------------------------------------
    def _encode(self, tok, pos_tok, keep=None):
        h = self.patch_embed(tok) + pos_tok
        if keep is not None:
            h = torch.gather(h, 1, keep.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return self.to_latent(self.enc_norm(self.encoder(h)))

    def _decode(self, z, pos_dec, ids_restore=None):
        h = self.from_latent(z)
        if ids_restore is not None:                           # re-insert mask tokens, restore order
            B, L = ids_restore.shape
            m = self.mask_token.expand(B, L - h.shape[1], -1)
            h = torch.gather(torch.cat([h, m], 1), 1, ids_restore.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return self.head(self.dec_norm(self.decoder(h + pos_dec)))

    @torch.no_grad()
    def encode_latent(self, x, pos):
        tok, N = self.patchify(x)
        return self._encode(tok, self._pos_tokens(pos, N, self.D, self.pos_enc))

    def decode_latent(self, z, pos, T):
        C = pos.shape[1]
        N = z.shape[1] // C
        out = self._decode(z, self._pos_tokens(pos, N, self.Dd, self.dec_pos))
        return self.unpatchify(out, C)[..., :T]

    # -- pretraining ---------------------------------------------------------
    def random_keep(self, B, C, N, mask_ratio, channel_prob, device):
        """ids_keep, ids_restore, mask(1=masked).  With prob channel_prob a sample masks WHOLE
        channels (noise is shared by all of a channel's tokens), otherwise random tokens."""
        L = C * N
        tok_noise = torch.rand(B, L, device=device)
        ch_noise = torch.rand(B, C, 1, device=device).expand(B, C, N).reshape(B, L)
        use_ch = (torch.rand(B, 1, device=device) < channel_prob)
        noise = torch.where(use_ch, ch_noise + 1e-4 * tok_noise, tok_noise)
        ids_shuffle = noise.argsort(1)
        ids_restore = ids_shuffle.argsort(1)
        n_keep = max(1, int(L * (1 - mask_ratio)))
        mask = torch.ones(B, L, device=device)
        mask[:, :n_keep] = 0
        return ids_shuffle[:, :n_keep], ids_restore, torch.gather(mask, 1, ids_restore)

    def forward(self, x, pos, mask_ratio=0.5, channel_prob=0.5):
        tok, N = self.patchify(x)
        B, C = x.shape[0], x.shape[1]
        keep, restore, mask = self.random_keep(B, C, N, mask_ratio, channel_prob, x.device)
        z = self._encode(tok, self._pos_tokens(pos, N, self.D, self.pos_enc), keep)
        pred = self._decode(z, self._pos_tokens(pos, N, self.Dd, self.dec_pos), restore)
        err = ((pred - tok) ** 2).mean(-1)
        return (err * mask).sum() / mask.sum().clamp_min(1), pred, mask
