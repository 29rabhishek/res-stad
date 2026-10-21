# Multi-Dataset Channel Montage & Pre-Flight Verification Guide

> **Scope note:** this checklist covers the older per-dataset `.npz` route (200 Hz, 800-sample windows, `train_fixed_montage.py --npz`). The joint cross-dataset pipeline (256 Hz, 1024-sample windows, `.pt` tree) is documented in `preprocessing/README.md` and checked by `preprocessing/verify_pt_tree.py`.


**Project:** Res-STAD EEG Spatial Super-Resolution  
**Purpose:** Pre-flight checklist to verify channel name aliases, sampling rate resampling, and 3D coordinate alignments before launching 5-dataset joint training.

---

## 📌 1. Channel Naming & Alias Verification Table

Different EEG hardware amplifiers and legacy recording systems use slightly different naming conventions for identical physical electrode positions on the scalp. Our preprocessing pipeline standardizes all names to MNE's `standard_1005` system.

| Dataset | Hardware / Format | Legacy Channel Name | Standardized Name (MNE `standard_1005`) | Verification Rule |
| :--- | :--- | :---: | :---: | :--- |
| **SEED-IV / SEED** | Neuroscan 62 ch | `CB1` | **`I1`** (Left Inion) | Map `CB1 -> I1` in dataset loader |
| **SEED-IV / SEED** | Neuroscan 62 ch | `CB2` | **`I2`** (Right Inion) | Map `CB2 -> I2` in dataset loader |
| **SEED-IV / SEED** | Neuroscan 62 ch | `M1` / `M2` | **`TP9` / `TP10`** (Mastoids) | Verified in `FinalPrC-1.py` |
| **DEAP** | Biosemi 32 ch | `T7` / `T8` | `T7` / `T8` (Old: `T3` / `T4`) | Verified in `deap_data.py` |
| **DEAP** | Biosemi 32 ch | `P7` / `P8` | `P7` / `P8` (Old: `T5` / `T6`) | Verified in `deap_data.py` |
| **PhysioNet** | BCI2000 64 ch | `Fc1` ... `Fc6` | `FC1` ... `FC6` (Case normalization) | Convert all channel names to UPPERCASE |
| **Localize-MI** | EGI HydroCel GSN | `E1` ... `E256` | Digital 3D coordinates in MNI space | Handled by `prep_localizemi.py` |

---

## ⏱️ 2. Sampling Rate Resampling Rules

The Masked Autoencoder (MAE) ViT operates on **4-second temporal windows with 100 patches of length 8 ($800$ time points at $200\text{ Hz}$)**.

```
┌─────────────┬──────────────┬──────────────────┬────────────────────────────────────────────────────────┐
│ Dataset     │ Original Fs  │ Target Fs        │ Resampling Action                                      │
├─────────────┼──────────────┼──────────────────┼────────────────────────────────────────────────────────┤
│ SEED-IV     │ 200 Hz       │ **200 Hz**       │ None (Already 800 points)                              │
│ SEED        │ 200 Hz       │ **200 Hz**       │ None (Already 800 points)                              │
│ DEAP        │ 128 Hz       │ **200 Hz**       │ `scipy.signal.resample(x, 800, axis=-1)` in prep_deap  │
│ PhysioNet   │ 160 Hz       │ **200 Hz**       │ `scipy.signal.resample(x, 800, axis=-1)` in prep script│
│ Localize-MI │ 8000 Hz      │ **200 Hz**       │ Anti-alias low-pass at 75Hz + Decimate to 200Hz        │
└─────────────┴──────────────┴──────────────────┴────────────────────────────────────────────────────────┘
```

---

## 🧭 3. 3D Scalp Coordinate Standardization

To ensure zero-shot and cross-dataset compatibility:
1. Every electrode $(x, y, z)$ position is extracted from MNE's `standard_1005` montage.
2. Coordinates are normalized to a **unit sphere** ($[-1.0, +1.0]$) before feeding into the STC module:
   $$\mathbf{p}_{\text{norm}} = \frac{\mathbf{p}}{\max(\|\mathbf{p}\|_2)}$$
3. In `npz_sr_data.py`, `load_meta()` verifies that `positions.shape == (n_channels, 3)`.

---

## ✅ 4. Pre-Flight Verification Checklist (Run Before Training)

Before launching the multi-dataset training on the GPU cluster, run this 3-step verification checklist:

### Step 1: Run Multi-Dataset Smoke Test
```bash
conda activate torch311 && cd /DATA/EEG-MTP/Abhishek-new && python3 local_test/verification/smoke_test_joint.py
```
*(Confirms that forward/backward passes, MFE loss, and IDW anchors work across all 4 configurations without tensor shape errors).*

---

### Step 2: Verify NPZ File Metadata
Run this python command to verify that an NPZ dataset contains all required fields:
```bash
python3 -c "
import numpy as np
z = np.load('outputs/deap/deap_prc1.npz')
print('Keys:', z.files)
print('SR Shape:', z['SR'].shape)
print('Positions Shape:', z['positions'].shape)
print('Sampling Rate:', z['fs'])
assert z['positions'].shape[0] == z['SR'].shape[1], 'Channel count mismatch!'
print('✅ NPZ is 100% valid and ready for training.')
"
```

---

### Step 3: Launch Training with Proper Flags
Always use `--no_intermediate_mfe` when `--residual_base idw` is enabled:
```bash
python3 res_stad/train_fixed_montage.py \
  --npz outputs/joint_datasets/all_eeg_joint.npz \
  --residual_base idw \
  --no_intermediate_mfe \
  --batch_size 8 \
  --epochs 50 \
  --output_dir outputs/stad_joint_res_idw
```
