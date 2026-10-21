"""PhysioNet EEG Motor Movement/Imagery (109 subjects x 14 runs, 160 Hz, 64 ch) -> shared PrC-1 .pt tree.

    python preprocessing/datasets/physionet_to_pt.py --out /path/to/pt_root --workers 32
    python preprocessing/datasets/physionet_to_pt.py --out /tmp/pt_smoke --limit 3      # smoke test

Input: the .fif files written by convert_edf_to_fif.py (clean channel names, montage attached).
Recorded in the US: a 60 Hz line is visible in the data (no 50 Hz), so it gets a 60 Hz notch.
Task events (T0/T1/T2) are ignored: spatial super-resolution does not need them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from run_dataset import Loaded, Recording, run      # first: pins BLAS threads
from mne_io import read_eeg

DEFAULT_SRC = "/bhallukah/s24013/Datasets_ihub_project/physionet_motor_img_dataset/physionet_motor_img_fif"


def discover(src):
    return [Recording(subject=p.parent.name, name=p.stem.replace("_raw", ""), path=p)
            for p in sorted(Path(src).glob("S*/*_raw.fif"))]


def load(rec):
    x, fs, names = read_eeg(rec.path)
    return Loaded([x], fs, names)


if __name__ == "__main__":
    run("physionet", discover, load, notch=(60.0,), default_src=DEFAULT_SRC, role="train")
