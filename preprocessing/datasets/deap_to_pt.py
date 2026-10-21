"""DEAP (32 subjects, 32 EEG channels, 512 Hz) -> shared PrC-1 .pt tree.

    python preprocessing/datasets/deap_to_pt.py --out /path/to/pt_root --workers 32

Input: DEAP_fif/sXX/sXX_raw.fif (the 32 EEG channels of the original BDF, montage attached).
The whole ~64 min session is one continuous segment.  Emotion labels are NOT attached:
DEAP's 63 s trials have to be cut from the BDF Status channel, and the old "40 x 60 s from
sample 0" slicing in preprocessing/deap/FinalPrC-1.py does not match them.  Super-resolution
does not need labels; add them from the Status events if downstream classification is wanted.
Recorded in the Netherlands: 50 Hz mains.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from run_dataset import Loaded, Recording, run
from mne_io import read_eeg

DEFAULT_SRC = "/bhallukah/s24013/Datasets_ihub_project/DEAP_datasets/DEAP_fif"


def discover(src):
    return [Recording(subject=p.parent.name, name=p.stem.replace("_raw", ""), path=p)
            for p in sorted(Path(src).glob("s*/*_raw.fif"))]


def load(rec):
    x, fs, names = read_eeg(rec.path, n_first=32)
    return Loaded([x], fs, names)


if __name__ == "__main__":
    run("deap", discover, load, notch=(50.0,), default_src=DEFAULT_SRC, role="train")
