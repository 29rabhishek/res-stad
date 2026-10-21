"""Channel name -> 3D scalp position, the single source of truth for the .pt contract.

Positions always come from the standard_1005 montage BY NAME, never from an
array index, so the same electrode gets the same coordinate in every dataset.
Raises on an unknown name instead of inventing a position (a silent montage
mismatch once cost a baseline 0.44 PCC).
"""
import functools

import numpy as np

_ALIAS = {"CB1": "I1", "CB2": "I2", "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


@functools.lru_cache(maxsize=1)
def _lookup():
    import mne
    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    return {k.lower(): v for k, v in pos.items()}


def channel_positions(names):
    """(C, 3) float32 coordinates in metres for a list of channel names."""
    table = _lookup()
    out, missing = [], []
    for n in names:
        key = _ALIAS.get(str(n).upper(), str(n)).lower()
        if key in table:
            out.append(table[key])
        else:
            missing.append(n)
    if missing:
        raise KeyError(f"channels not placed on standard_1005: {missing}")
    return np.stack(out).astype(np.float32)
