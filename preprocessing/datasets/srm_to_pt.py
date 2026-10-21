"""SRM resting-state EEG (OpenNeuro ds003775: 111 subjects, 64 ch BioSemi, 1024 Hz, 4 min eyes-closed) -> shared PrC-1 .pt tree.

    python preprocessing/datasets/srm_to_pt.py --out /path/to/pt_root --workers 32

This is the HELD-OUT test dataset: every subject (both sessions, t1 and t2) goes to split=test,
so nothing from it can reach training, validation, checkpoint choice or latent_scale.
The authors already re-referenced to the average; PrC-1 does the same, so nothing changes there.
Recorded in Norway: 50 Hz mains.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from run_dataset import Loaded, Recording, run
from mne_io import read_eeg

DEFAULT_SRC = "/bhallukah/s24013/Datasets_ihub_project/ds003775/ds003775-download"


def discover(src):
    out = []
    for p in sorted(Path(src).glob("sub-*/ses-*/eeg/*_eeg.edf")):
        name = p.name.replace("_eeg.edf", "").split("_", 1)[1]        # ses-t1_task-resteyesc
        out.append(Recording(subject=p.parts[-4], name=name, path=p))
    return out


def load(rec):
    x, fs, names = read_eeg(rec.path)
    return Loaded([x], fs, names)


if __name__ == "__main__":
    run("srm", discover, load, notch=(50.0,), default_src=DEFAULT_SRC, role="test")
