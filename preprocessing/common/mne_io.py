"""Read any MNE-readable EEG recording as (C, T) microvolts."""
import os
import re
import tempfile
from pathlib import Path

import mne


def _read(path, n_first):
    raw = mne.io.read_raw(str(path), preload=False, verbose="ERROR")
    if n_first:
        raw.pick(raw.ch_names[:n_first])
    raw.pick("eeg")
    raw.load_data(verbose="ERROR")
    return raw.get_data() * 1e6, float(raw.info["sfreq"]), list(raw.ch_names)


def _copy_with_valid_start_time(path):
    """EDF/BDF header bytes 176-183 hold the start time 'hh.mm.ss'.  A recorder rounding bug can write
    seconds = 60 (SRM sub-041: '10.55.60'), which MNE refuses to parse.  The time is metadata only:
    return a temporary copy with it clamped; the signal bytes are untouched."""
    data = bytearray(Path(path).read_bytes())
    m = re.fullmatch(rb"(\d\d)\.(\d\d)\.(\d\d)", bytes(data[176:184]))
    if m is None:
        raise ValueError(f"{path}: unparsable EDF start time {bytes(data[176:184])!r}")
    h, mi, s = min(int(m[1]), 23), min(int(m[2]), 59), min(int(m[3]), 59)
    data[176:184] = f"{h:02d}.{mi:02d}.{s:02d}".encode()
    fd, tmp = tempfile.mkstemp(suffix=Path(path).suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return tmp


def read_eeg(path, n_first=None):
    """-> (data_uV float64 (C, T), fs, channel_names).  EEG channels only; n_first keeps the
    first n channels of the file (DEAP's BDF has 8 peripheral channels after the 32 EEG ones)."""
    try:
        return _read(path, n_first)
    except ValueError as e:
        if "must be in" not in str(e):                 # only the header-timestamp problem is repaired here
            raise
    tmp = _copy_with_valid_start_time(path)
    try:
        return _read(tmp, n_first)
    finally:
        os.unlink(tmp)
