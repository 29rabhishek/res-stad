"""THINGS-EEG2 (OpenNeuro nm000232: 10 subjects x 4 sessions, 63 ch, 1000 Hz, BIDS BDF) -> shared PrC-1 .pt tree.

    python preprocessing/datasets/things_eeg2_to_pt.py --out /path/to/pt_root --workers 32

Every run (train, test, rest) of every session is one recording.  Stimulus events are ignored.
The source files already carry an online 0.1-100 Hz band-pass; the online reference electrode is
not stored (PrC-1 re-references to the common average).  50 Hz mains.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from run_dataset import Loaded, Recording, run
from mne_io import read_eeg

DEFAULT_SRC = "/bhallukah/s24013/Datasets_ihub_project/nm000232"


def discover(src):
    out = []
    for p in sorted(Path(src).glob("sub-*/ses-*/eeg/*_eeg.bdf")):
        name = p.name.replace("_eeg.bdf", "").split("_", 1)[1]        # ses-01_task-train_run-01
        out.append(Recording(subject=p.parts[-4], name=name, path=p))
    return out


def load(rec):
    x, fs, names = read_eeg(rec.path)
    return Loaded([x], fs, names)


if __name__ == "__main__":
    run("things_eeg2", discover, load, notch=(50.0,), default_src=DEFAULT_SRC, role="train")
