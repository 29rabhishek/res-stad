"""Deterministic estimates of all channels from the observed ones, each a fixed
linear map W (C x n_obs):  full = W @ observed.

  idw    inverse-distance weighting over the k nearest observed electrodes
  spline spherical spline (MNE), from electrode positions only
  ridge  least-squares map fitted on the TRAIN subjects, ridge strength chosen
         on the VAL subjects (per-channel PCC on unobserved channels)

Used two ways: as baselines in bench_npz_stad.py, and as the anchor for
residual STAD (--residual_base), where the diffusion model only learns
(truth - anchor).  SRGDiff's residual module regresses the clean latent from
the low-density input and adds it at every step; an explicit anchor is the
same idea with a transparent, training-free (or linear) regressor.
"""
import numpy as np
import torch


def idw_matrix(positions, lr_idx, k=4):
    pos = np.asarray(positions, float); pos = pos / np.abs(pos).max()
    d = np.linalg.norm(pos[:, None, :] - pos[lr_idx][None, :, :], axis=-1)
    order = np.argsort(d, axis=1)[:, :k]
    w = 1.0 / np.maximum(np.take_along_axis(d, order, axis=1), 1e-6)
    w = w / w.sum(axis=1, keepdims=True)
    W = np.zeros((len(pos), len(lr_idx)))
    np.put_along_axis(W, order, w, axis=1)
    return W


def spline_matrix(names, positions, fs, lr_idx):
    import mne
    mne.set_log_level('ERROR')
    C = len(names)
    info = mne.create_info(list(names), float(fs), "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, positions)),
                                                   coord_frame="head"))
    eye = np.zeros((C, len(lr_idx))); eye[lr_idx, np.arange(len(lr_idx))] = 1.0
    raw = mne.io.RawArray(eye, info, verbose=False)
    miss = [i for i in range(C) if i not in set(np.asarray(lr_idx).tolist())]
    raw.info["bads"] = [names[i] for i in miss]
    raw.interpolate_bads(mode="accurate", reset_bads=True, verbose=False)
    return raw.get_data()


def _perchan_miss(pred, targ, valid, miss):
    p = pred - pred.mean(-1, keepdims=True); t = targ - targ.mean(-1, keepdims=True)
    r = (p * t).sum(-1) / np.sqrt((p ** 2).sum(-1) * (t ** 2).sum(-1) + 1e-12)
    m = valid & miss[None]
    return float((r * m).sum() / max(m.sum(), 1))


def ridge_matrix(npz_path, lr_idx, lambdas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), verbose=True):
    """Fit W on train subjects, pick ridge strength on val subjects.

    Only RECORDED target channels enter the fit (spline-repaired ones are
    masked out per window), so the map is not taught to imitate the spline.
    """
    from dataset import npz_sr_data
    lr_idx = np.asarray(lr_idx, int)
    z = np.load(npz_path, allow_pickle=False)
    meta = npz_sr_data.load_meta(npz_path)
    sid = z['subject_ids'].astype(str)
    X_all, bad_all = z['SR'], z['bad_masks'].astype(bool)
    C = X_all.shape[1]
    miss = np.ones(C, bool); miss[lr_idx] = False

    tr = npz_sr_data.split_indices(npz_path, 'train')
    n = len(lr_idx)
    G = np.zeros((n, n)); Xc = np.zeros((C, n)); rec = np.zeros(C)
    for s0 in range(0, len(tr), 1000):                   # chunked: DEAP train is ~2 GB in float64
        ix = tr[s0:s0 + 1000]
        Xb = X_all[ix].astype(np.float64); keep = (~bad_all[ix]).astype(np.float64)
        L = Xb[:, lr_idx, :]
        G += np.einsum('nit,njt->ij', L, L)
        # cross-covariance per target channel, only from windows where it was recorded
        Xc += np.einsum('nct,njt->cj', Xb * keep[:, :, None], L)
        rec += keep.sum(0)
    # Shared Gram with per-target rescaling: exact when nothing is repaired,
    # a close approximation when few channels are.
    frac = (rec / len(tr))[:, None].clip(1e-3)
    scale = np.trace(G) / len(lr_idx)

    va = npz_sr_data.split_indices(npz_path, 'val')[:2000]
    Xva, Vva = X_all[va].astype(np.float64), ~bad_all[va]
    best = None
    for lam in lambdas:
        W = (Xc / frac) @ np.linalg.inv(G + lam * scale * np.eye(len(lr_idx)))
        W[lr_idx] = np.eye(len(lr_idx))                 # observed channels pass through
        pred = np.einsum('cj,njt->nct', W, Xva[:, lr_idx, :])
        s = _perchan_miss(pred, Xva, Vva, miss)
        if verbose:
            print(f"  ridge lambda={lam:g}: val PCC_miss={s:.4f}")
        if best is None or s > best[0]:
            best = (s, lam, W)
    if verbose:
        print(f"  ridge: chose lambda={best[1]:g} (val PCC_miss {best[0]:.4f})")
    return best[2]


def build(kind, npz_path, lr_idx, k=4):
    from dataset import npz_sr_data
    meta = npz_sr_data.load_meta(npz_path)
    if kind == 'idw':
        return idw_matrix(meta['positions'], lr_idx, k)
    if kind == 'spline':
        return spline_matrix(meta['names'], meta['positions'], meta['fs'], lr_idx)
    if kind == 'ridge':
        return ridge_matrix(npz_path, lr_idx)
    raise ValueError(kind)


class LinearBase:
    """Callable anchor: (B, n_obs, T) -> (B, C, T)."""

    def __init__(self, W, device='cpu'):
        self.W = torch.as_tensor(np.asarray(W), dtype=torch.float32, device=device)

    def to(self, device):
        self.W = self.W.to(device); return self

    def __call__(self, lr):
        return torch.einsum('cl,blt->bct', self.W.to(lr.dtype), lr)
