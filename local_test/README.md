# Diagnostic & Benchmark Suite (`local_test/`)

This directory contains the unified evaluation benchmark suite, mathematical diagnostic probes, and cross-dataset preparation tools for EEG Spatial Super-Resolution.

---

## 📁 File Manifest & Descriptions

| File | Purpose | Key Usage |
| :--- | :--- | :--- |
| **`benchmarks/bench_all.py`** | Unified Evaluation Suite | Tests any trained model against all classical baselines (Nearest Neighbor, Spherical Spline, IDW, DDIM) on held-out test subjects. |
| **`diagnostics/diag_cond_ceiling.py`** | Theoretical Capacity Probe | Mathematically measures the maximum achievable correlation ceiling of the Spatio-Temporal Condition (STC) module. |
| **`diagnostics/diag_latent.py`** | Latent Scale Probe | Checks the standard deviation of MAE latents against diffusion noise and measures autoencoder round-trip reconstruction. |
| **`diagnostics/diag_tsweep.py`** | Timestep Sweep Probe | Sweeps diffusion reverse starting timesteps $t \in [100, 999]$ to determine the optimal noise schedule. |
| **`data_prep/prep_deap.py`** | DEAP NPZ Builder | Converts DEAP into a self-describing NPZ with 3D electrode coordinates (fixed-montage multi-dataset route). For cross-montage joint training use `preprocessing/` instead. |
| **`data_prep/prep_localizemi.py`** | Localize-MI NPZ Builder | Converts 256-channel Localize-MI data into a self-describing NPZ for high-density super-resolution. |

Also here: `verification/` (`verify_joint.py` invariants of the position-based joint model, `smoke_test_joint.py`, `verify_fixes.py`), `downstream/` (emotion classification on reconstructed EEG), `scripts/` (SLURM / rsync helpers). Probes and benchmarks target the fixed-montage models; joint models are evaluated with `res_stad/train_joint.py eval`.

---

## 🚀 How to Run Benchmarks & Diagnostics

### 1. Run Comprehensive Benchmark on Held-Out Test Subjects:
```bash
python3 local_test/benchmarks/bench_all.py \
  --data_path /DATA/EEG-MTP/seed4/eeg_processed_data \
  --mae outputs/mae/fold_0/best_model.pth \
  --stad outputs/stad_residual_idw/best_stad_model.pth \
  --hr_channels 31 \
  --lr_channels 16 \
  --residual_base idw \
  --n 512
```

### 2. Measure Conditioning Capacity Ceiling:
```bash
python3 local_test/diagnostics/diag_cond_ceiling.py \
  --data_path /DATA/EEG-MTP/seed4/eeg_processed_data \
  --mae outputs/mae/fold_0/best_model.pth \
  --lr_channels 16 \
  --n 256
```

### 3. Check Latent Spread & MAE Round-Trip:
```bash
python3 local_test/diagnostics/diag_latent.py \
  --seed4_dir /DATA/EEG-MTP/seed4/eeg_processed_data \
  --mae outputs/mae/fold_0/best_model.pth \
  --n 256
```

### 4. Build a DEAP NPZ (fixed-montage multi-dataset route):
```bash
python3 local_test/data_prep/prep_deap.py \
  --src /DATA/EEG-MTP/DEAP \
  --out outputs/deap/deap_prc1.npz
```
