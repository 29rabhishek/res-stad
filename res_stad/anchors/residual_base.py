"""IDW interpolation base for residual-target training.

Measured on SEED-IV test subjects (per-channel PCC):
    IDW alone                                  0.8482
    architecture ceiling, raw target           0.8625   (+0.014 over IDW)
    architecture ceiling, residual target      0.8924   (+0.044 over IDW)

Predicting (truth - IDW) instead of truth roughly triples the margin the
architecture can reach, because the model no longer has to spend capacity
reproducing the smooth spatial component IDW computes analytically.
"""
import numpy as np
import torch

SEED_IV_CHANNELS = (
    "FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ","F2","F4","F6","F8",
    "FT7","FC5","FC3","FC1","FCZ","FC2","FC4","FC6","FT8","T7","C5","C3","C1",
    "CZ","C2","C4","C6","T8","TP7","CP5","CP3","CP1","CPZ","CP2","CP4","CP6",
    "TP8","P7","P5","P3","P1","PZ","P2","P4","P6","P8","PO7","PO5","PO3","POZ",
    "PO4","PO6","PO8","CB1","O1","OZ","O2","CB2")

# CB1/CB2 are SEED's names for the I1/I2 positions; MNE's montages use I1/I2.
_ALIAS = {"CB1": "I1", "CB2": "I2"}
_FIX = {"Fp1":"Fp1","Fpz":"Fpz","Fp2":"Fp2","Af3":"AF3","Af4":"AF4","Ft7":"FT7",
    "Fc5":"FC5","Fc3":"FC3","Fc1":"FC1","Fcz":"FCz","Fc2":"FC2","Fc4":"FC4",
    "Fc6":"FC6","Ft8":"FT8","Tp7":"TP7","Cp5":"CP5","Cp3":"CP3","Cp1":"CP1",
    "Cpz":"CPz","Cp2":"CP2","Cp4":"CP4","Cp6":"CP6","Tp8":"TP8","Po7":"PO7",
    "Po5":"PO5","Po3":"PO3","Poz":"POz","Po4":"PO4","Po6":"PO6","Po8":"PO8",
    "I1":"I1","I2":"I2","Oz":"Oz"}


def _mne_names():
    out = []
    for ch in SEED_IV_CHANNELS:
        c = _ALIAS.get(ch.upper(), ch)
        c = c[0].upper() + c[1:].lower() if len(c) > 1 else c.upper()
        out.append(_FIX.get(c, c))
    return out


def electrode_positions(montage: str = "standard_1005", names=None) -> np.ndarray:
    """(62, 3) coordinates, scaled so the largest absolute value is 1.

    Raises rather than falling back to a synthetic grid: a silent montage
    mismatch previously made a nearest-electrode baseline score 0.356 instead
    of 0.793, which is the kind of error no downstream number reveals.
    """
    import mne
    ch_pos = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    lookup = {k.lower(): v for k, v in ch_pos.items()}
    names = _mne_names() if names is None else list(names)
    missing = [n for n in names if n.lower() not in lookup]
    if missing:
        raise KeyError(f"channels not placed on montage {montage!r}: {missing}")
    pos = np.stack([lookup[n.lower()] for n in names])
    return pos / np.abs(pos).max()


class IDWBase:
    """Inverse-distance weighting over the k nearest observed electrodes.

    Weights depend only on geometry, so they are built once and reused.
    """

    def __init__(self, lr_indices, k: int = 4, device="cpu", n_channels: int = 62,
                 positions=None):
        if positions is None:
            pos = electrode_positions()
        else:
            pos = np.asarray(positions, float); pos = pos / np.abs(pos).max()
        n_channels = len(pos)
        lr_indices = np.asarray(lr_indices, dtype=int)
        dist = np.linalg.norm(
            pos[:, None, :] - pos[lr_indices][None, :, :], axis=-1)
        order = np.argsort(dist, axis=1)[:, :k]
        w = 1.0 / np.maximum(np.take_along_axis(dist, order, axis=1), 1e-6)
        w = w / w.sum(axis=1, keepdims=True)
        self.k = k
        self.n_channels = n_channels
        self.lr_indices = torch.as_tensor(lr_indices, device=device, dtype=torch.long)
        self.order = torch.as_tensor(order, device=device, dtype=torch.long)
        self.weights = torch.as_tensor(w, device=device, dtype=torch.float32)

    def to(self, device):
        self.lr_indices = self.lr_indices.to(device)
        self.order = self.order.to(device)
        self.weights = self.weights.to(device)
        return self

    def __call__(self, lr_eeg: torch.Tensor) -> torch.Tensor:
        """(B, 16, T) observed channels -> (B, 62, T) interpolated."""
        B, _, T = lr_eeg.shape
        gathered = lr_eeg[:, self.order.reshape(-1), :]
        gathered = gathered.reshape(B, self.n_channels, self.k, T)
        return (gathered * self.weights[None, :, :, None]).sum(dim=2)
