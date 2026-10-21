"""Montage-independent position features.

Everything here is a function of electrode (x, y, z) only (positions already
divided by dataset.pt_joint_data.POS_SCALE), so batches may mix montages.

* FourierPos          - learned MLP over multi-frequency sin/cos of xyz.
* UniversalHarmonics  - graph-Laplacian eigenvectors of ONE fixed graph (the whole
                        standard_1005 montage), evaluated at any electrode by
                        inverse-distance interpolation over the nearest graph nodes.
                        The k basis functions mean the same thing for every dataset,
                        unlike eigenvectors of a per-montage graph.
* spherical_harmonics - real SH l=1..2 (8 functions) of the electrode direction;
                        the no-graph ablation.
* sincos_time         - fixed 1-D sin/cos table for patch index.
"""
import math

import numpy as np
import torch
import torch.nn as nn

POS_SCALE = 0.12


class FourierPos(nn.Module):
    def __init__(self, dim, n_freq=8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi / 2, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 + 6 * n_freq, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, pos):                                   # (..., 3) -> (..., dim)
        a = pos.unsqueeze(-1) * self.freqs                    # (..., 3, F)
        f = torch.cat([pos, a.sin().flatten(-2), a.cos().flatten(-2)], dim=-1)
        return self.mlp(f)


def sincos_time(n, dim, device=None):
    pos = torch.arange(n, dtype=torch.float32, device=device)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


def spherical_harmonics(pos):
    """(B, C, 3) -> (B, C, 8): real SH l=1,2 of the unit direction."""
    u = pos / pos.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    x, y, z = u.unbind(-1)
    return torch.stack([x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], -1)


class UniversalHarmonics(nn.Module):
    def __init__(self, k=16, n_neighbors=6, n_interp=3, nodes=None, basis=None):
        super().__init__()
        if nodes is None:
            nodes, basis = self.build(k, n_neighbors)
        self.k, self.n_interp = basis.shape[1], n_interp
        self.register_buffer("nodes", torch.as_tensor(nodes, dtype=torch.float32))
        self.register_buffer("basis", torch.as_tensor(basis, dtype=torch.float32))

    @staticmethod
    def build(k, n_neighbors):
        import mne
        from scipy.sparse import csgraph
        from sklearn.neighbors import kneighbors_graph
        ch = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
        nodes = np.stack(list(ch.values())).astype(np.float32) / POS_SCALE
        A = kneighbors_graph(nodes, n_neighbors, mode="connectivity", include_self=False).toarray()
        A = np.maximum(A, A.T)
        _, vec = np.linalg.eigh(csgraph.laplacian(A, normed=True))
        vec = vec[:, 1:k + 1]                                  # skip the constant mode
        vec = vec * np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])   # fix signs once
        return nodes, vec.astype(np.float32)

    def forward(self, pos):                                    # (B, C, 3) -> (B, C, k)
        d = torch.cdist(pos, self.nodes.expand(pos.shape[0], -1, -1))
        dk, idx = d.topk(self.n_interp, dim=-1, largest=False)
        w = 1.0 / dk.clamp_min(1e-4)
        w = w / w.sum(-1, keepdim=True)
        return (self.basis[idx] * w.unsqueeze(-1)).sum(2)
