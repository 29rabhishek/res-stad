"""Classical interpolation baselines for the joint (position-based) evaluation.

All take the same batch dict as the model (dataset.pt_joint_data keys) and return a (B, C, T)
reconstruction in the same normalised units, so they are scored by train_joint.score() exactly
like the model:

    nearest_electrode(lr, lr_pos, pos)   copy the closest observed electrode (3-D distance)
    idw                                  anchors.idw_pos.idw (already used as the Res-STAD anchor)
    SplineBaseline()(b)                  MNE spherical-spline interpolation ('accurate' mode)

The spherical spline is linear in the observed channels, so one MNE call per (montage, observed
set) gives a weight matrix W (missing x observed) that is cached and applied by matrix product.
That is exact (checked against a direct per-window MNE call in local_test/verification/verify_joint.py)
and turns minutes per dataset into seconds.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from dataset.pt_joint_data import POS_SCALE

_PREPROC = Path(__file__).resolve().parents[2] / "preprocessing" / "common"


def nearest_electrode(lr, lr_pos, pos):
    """lr (B,K,T), lr_pos (B,K,3), pos (B,C,3) -> (B,C,T): each channel copies its nearest observed electrode."""
    idx = torch.cdist(pos, lr_pos).argmin(dim=-1)                      # (B, C)
    return torch.gather(lr, 1, idx.unsqueeze(-1).expand(-1, -1, lr.shape[-1]))


class SplineBaseline:
    """Spherical-spline interpolation with the same head-sphere origin as the PrC-1 channel repair."""

    def __init__(self):
        if str(_PREPROC) not in sys.path:
            sys.path.insert(0, str(_PREPROC))
        from prc1_core import Interpolator            # one implementation of the spline, shared with preprocessing
        self._Interpolator = Interpolator
        self._cache = {}

    def _weights(self, pos_m, lr_idx, C):
        """pos_m (C,3) metres, lr_idx (K,) -> W (C-K, K) numpy: missing = W @ observed."""
        K = len(lr_idx)
        observed = np.zeros(C, bool); observed[lr_idx] = True
        interp = self._Interpolator([f"c{i}" for i in range(C)], pos_m, 256.0)
        basis = np.zeros((C, K))
        basis[lr_idx, np.arange(K)] = 1.0                              # column j: unit signal on observed channel j
        out = interp(basis, ~observed)                                 # linear map applied to each unit column
        return out[~observed], np.flatnonzero(~observed)

    def __call__(self, b):
        lr, lr_idx, pos = b["lr"], b["lr_idx"], b["pos"]
        B, K, T = lr.shape
        C = pos.shape[1]
        did = int(b["dataset_id"][0])
        out = lr.new_zeros(B, C, T)
        for i in range(B):
            idx = lr_idx[i].cpu().numpy()
            key = (did, C, tuple(idx.tolist()), round(float(pos[i].sum()), 4))
            if key not in self._cache:
                W, miss = self._weights((pos[i] * POS_SCALE).cpu().numpy().astype(float), idx, C)
                self._cache[key] = (torch.as_tensor(W, dtype=lr.dtype, device=lr.device),
                                    torch.as_tensor(miss, device=lr.device))
            W, miss = self._cache[key]
            out[i, lr_idx[i]] = lr[i]                                   # observed channels are kept, as MNE does
            out[i, miss] = W @ lr[i]
        return out
