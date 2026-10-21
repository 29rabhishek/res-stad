"""DEAP definitions shared by preprocessing, MAE training, STAD training and
evaluation, so the channel order, observed subset and subject split cannot
drift between scripts.

Source data: DEAP's official preprocessed release (data_preprocessed_python,
sXX.dat).  Chosen over the raw BDF files because
  * every subject is already in ONE channel order (Geneva).  The raw BDFs of
    s01-s22 (Twente) and s23-s32 (Geneva) use different orders.
  * trials are already cut at the stimulus markers.  Slicing the raw file into
    consecutive 60 s chunks from the start of the recording does not give the
    trials.
The release is 128 Hz, band-passed 4-45 Hz and EOG-corrected by the DEAP
authors, so PrC-1's filter stages have nothing left to do; the remaining PrC-1
stages (bad-channel spline repair, 4 s windows, global z-norm, tanh clip) are
applied in prep_deap.py.
"""
import numpy as np

# Order of the 32 EEG rows in data_preprocessed_python (DEAP documentation).
DEAP_CHANNELS = (
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "P3",
    "P7", "PO3", "O1", "Oz", "Pz", "Fp2", "AF4", "Fz", "F4", "F8", "FC6",
    "FC2", "Cz", "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2")

DEAP_FS = 128
TRIAL_BASELINE_S = 3          # each .dat trial starts with 3 s pre-stimulus
WINDOW_S = 4
WINDOW_LEN = WINDOW_S * DEAP_FS   # 512 samples -> 64 MAE patches of 8

# Observed electrodes, chosen by NAME from the standard 10-20 layout so the
# subset is symmetric and spread over the scalp (an index stride over the
# Geneva order is not: the order runs left hemisphere, then right).
LR_SUBSETS = {
    # classic 16-channel 10-20 montage -> 16->32 is 2x
    16: ("Fp1", "Fp2", "F7", "F3", "F4", "F8", "T7", "C3", "C4", "T8",
         "P7", "P3", "P4", "P8", "O1", "O2"),
    # 8-channel 10-20 subset -> 8->32 is 4x, the same ratio as SEED-IV 16->62
    8: ("Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"),
    # 4 channels -> 4->32 is 8x
    4: ("F3", "F4", "P3", "P4"),
}

# Fixed subject-level split, written into the NPZ by prep_deap.py and read
# from there by the MAE, STAD and the benchmark.
SPLIT = {
    "train": [f"s{i:02d}" for i in range(1, 25)],   # 24 subjects
    "val":   [f"s{i:02d}" for i in range(25, 28)],  # 3 subjects
    "test":  [f"s{i:02d}" for i in range(28, 33)],  # 5 subjects
}


def lr_indices(n_lr):
    if n_lr not in LR_SUBSETS:
        raise ValueError(f"no DEAP LR subset for {n_lr} channels; "
                         f"choose from {sorted(LR_SUBSETS)}")
    idx = np.array([DEAP_CHANNELS.index(c) for c in LR_SUBSETS[n_lr]], dtype=int)
    assert len(set(idx.tolist())) == n_lr
    return idx
