# Data Preprocessing Suite (`preprocessing/seed4/`)

This directory contains the standardized **PrC-1 Preprocessing Pipeline** developed at IIT Mandi, designed to preserve voltage phase integrity and inter-channel correlations.

---

## 📁 File Manifest & Descriptions

| File | Description |
| :--- | :--- |
| **`FinalPrC-1.py`** | Primary preprocessing engine: Applies $1.0\text{--}75.0\text{ Hz}$ zero-phase FIR bandpass filtering, $50\text{ Hz}$ notch filtering, segmentations into 4-second windows (800 sample points at 200 Hz), and generates `bad_channel_masks.npy`. |
| **`reconstruct_prc1.py`** | Data integrity verification tool: Checks preprocessed `.npy` files for NaN values, infinite bounds, and verifies that time alignments match trial metadata. |
| **`load_seed4_data.py`** | Helper module for reading raw `.mat` files from Shanghai Jiao Tong University's SEED-IV dataset. |

---

## 🚀 How to Run Preprocessing

### 1. Preprocess Raw SEED-IV Dataset:
```bash
python3 preprocessing/seed4/FinalPrC-1.py \
  --raw_dir /DATA/EEG-MTP/seed4/raw_data \
  --out_dir /DATA/EEG-MTP/seed4/eeg_processed_data
```

### 2. Verify Preprocessed Output Integrity:
```bash
python3 preprocessing/seed4/reconstruct_prc1.py \
  --data_dir /DATA/EEG-MTP/seed4/eeg_processed_data
```
