"""SEED-IV (15 subjects x 3 sessions x 24 trials, 62 ch, 200 Hz .mat) -> shared PrC-1 .pt tree.

    python preprocessing/datasets/seed4_to_pt.py --out /path/to/pt_root --workers 16

One recording = one .mat session; each of its 24 trials is its own segment, so filters never
cross a trial boundary and the emotion label (0 neutral, 1 sad, 2 fear, 3 happy) is attached to
every window as extra['label'].  Normalisation statistics are shared by the session's 24 trials
(the "session"-scope MAD of preprocessing/seed4/FinalPrC-1.py).  50 Hz mains.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from run_dataset import Loaded, Recording, run      # first: pins BLAS threads before numpy/scipy load

import scipy.io as sio

DEFAULT_SRC = "/bhallukah/s24013/Datasets_ihub_project/SEED_IV/SEED_IV_processed/eeg_raw_data"

CHANNELS = (
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ",
    "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2")
SESSION_LABELS = {
    "1": [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    "2": [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    "3": [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}
FS = 200


def discover(src):
    out = []
    for ses in "123":
        for p in sorted((Path(src) / ses).glob("*.mat")):
            out.append(Recording(subject=p.stem.split("_")[0], name=f"ses{ses}", path=p, meta=dict(session=ses)))
    return out


def load(rec):
    m = sio.loadmat(rec.path)
    trials = sorted((int(re.search(r"_eeg(\d+)$", k).group(1)), k) for k in m if re.search(r"_eeg\d+$", k))
    assert [i for i, _ in trials] == list(range(1, 25)), f"{rec.path.name}: expected eeg1..eeg24, got {trials[:3]}..."
    segs = [m[k] for _, k in trials]
    assert all(s.shape[0] == len(CHANNELS) for s in segs), f"{rec.path.name}: not 62 channels"
    return Loaded(segs, FS, list(CHANNELS), segment_labels=SESSION_LABELS[rec.meta["session"]])


if __name__ == "__main__":
    run("seed4", discover, load, notch=(50.0,), default_src=DEFAULT_SRC, role="train")
