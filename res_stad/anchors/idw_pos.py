"""Batched inverse-distance-weighting anchor from per-sample positions.

anchors/residual_base.IDWBase builds one fixed weight matrix per montage.  For
joint training the observed subset changes every sample and the montage changes
every batch, so the weights are computed from positions on the fly:

    anchor = idw(lr, lr_pos, pos)       lr (B,K,T), lr_pos (B,K,3), pos (B,C,3) -> (B,C,T)

An observed electrode sits at distance 0 from itself, so with the 1e-6 floor
its weight dominates and the anchor reproduces the recorded value there
(same behaviour as IDWBase).
"""
import torch


def idw(lr, lr_pos, pos, k=4, eps=1e-6):
    d = torch.cdist(pos, lr_pos)                              # (B, C, K)
    k = min(k, lr_pos.shape[1])
    dk, idx = d.topk(k, dim=-1, largest=False)                # (B, C, k)
    w = 1.0 / dk.clamp_min(eps)
    w = w / w.sum(-1, keepdim=True)
    B, C, _ = idx.shape
    T = lr.shape[-1]
    g = torch.gather(lr, 1, idx.reshape(B, C * k, 1).expand(-1, -1, T)).reshape(B, C, k, T)
    return (g * w.unsqueeze(-1)).sum(2)
