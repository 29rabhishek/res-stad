# Core STAD + MFE Production Engine (`res_stad/`)

This directory contains the active, production-ready implementation of **Res-STAD (Residual Spatio-Temporal Attention Diffusion)** with **Multi-Scale Fractal Energy (MFE)** Profile Loss.

### Two training paths

| Entry point | Montage handling | Use it for |
| :--- | :--- | :--- |
| **`train_fixed_montage.py`** | One fixed montage per run (SEED-IV, or one self-describing NPZ). Channels are identified by index. | The single-dataset Res-STAD results (SEED-IV 16 → 62). |
| **`train_joint.py`** | Position-based: every window carries its own electrode coordinates, so any mix of montages trains together. Logging, `--resume`, fixed-mask validation. | **Cross-dataset training** (DEAP + SEED-IV + PhysioNet + THINGS-EEG2, tested on held-out SRM). See the last section. |

---

## 📁 Layout

| Path | Contents |
| :--- | :--- |
| **`train_fixed_montage.py`** | Fixed-montage trainer: single-dataset Res-STAD (SEED-IV) or one NPZ of a single montage (stays at this level). |
| **`diffusion/`** | `stad_model.py` (full STAD model, latent scaling), `spatio_temporal_condition.py` (STC, keeps all C_LR x N_patches tokens), `mtd_dreamdiff.py` (multi-scale transformer denoiser), `diffusion_scheduler.py` (strided DDPM/DDIM with x0-clamping). |
| **`mae/`** | `mae_for_eeg.py` (MAE ViT backbone, `MAEforEEG`) and `mae_config.py` (`Config_MAE_SEED4`). |
| **`losses/`** | `mfe_profile_loss.py` - Multi-Scale Fractal Energy profile loss. |
| **`anchors/`** | `residual_base.py` (online IDW / spline anchors), `linear_bases.py` (offline linear anchor matrices). |
| **`dataset/`** | `npz_sr_data.py` (universal self-describing NPZ loader), `deap_data.py` (DEAP channel/montage constants). |
| **`evaluation/`** | `validate_mfe.py` - training-history analysis. |
| **`utils/`** | `utils.py` - positional-embedding and tensor helpers used by the MAE. |
| **Joint multi-dataset path** | `train_joint.py` (stages `mae` / `stad` / `eval`), `dataset/pt_joint_data.py` (loader over the shared `.pt` tree), `mae/mae_pos.py` (channel-agnostic MAE), `diffusion/stad_joint.py` + `stc_pos.py` + `pos_denoiser.py` + `pos_encoding.py` (position-based model, universal graph harmonics), `anchors/idw_pos.py` (per-batch IDW), `utils/run_logger.py` (console / `train.log` / `metrics.jsonl` / optional wandb). Data comes from `preprocessing/datasets/*_to_pt.py` (the older `preprocessing/common/to_pt.py` is the legacy NPZ converter). Invariants: `local_test/verification/verify_joint.py`. |
| **`artifacts/`** | Saved histories/logs of earlier SEED-IV runs. |

Imports are package-qualified (`from diffusion.stad_model import STADModel`). Put `res_stad/` on `sys.path` (running the main trainer does this automatically).

---

## 🚀 How to Run Training

### 1. Train Native Residual STAD on SEED-IV ($16 \to 62$ ch):
```bash
python3 res_stad/train_fixed_montage.py \
  --data_path /DATA/EEG-MTP/seed4/eeg_processed_data \
  --mae_checkpoint outputs/mae/fold_0/best_model.pth \
  --lr_channels 16 \
  --residual_base idw \
  --no_intermediate_mfe \
  --latent_scale 1.0 \
  --batch_size 8 \
  --mfe_channels 8 \
  --epochs 25 \
  --output_dir outputs/stad_residual_idw
```

### 2. Train on one multi-dataset NPZ with a single montage (fixed-montage route; for true cross-montage training use `train_joint.py` below):
```bash
python3 res_stad/train_fixed_montage.py \
  --npz outputs/joint_datasets/all_eeg_joint.npz \
  --residual_base idw \
  --no_intermediate_mfe \
  --batch_size 8 \
  --epochs 50 \
  --output_dir outputs/stad_joint_res_idw
```

### 3. Resume Training from a Checkpoint:
```bash
python3 res_stad/train_fixed_montage.py \
  --data_path /DATA/EEG-MTP/seed4/eeg_processed_data \
  --lr_channels 16 \
  --residual_base idw \
  --no_intermediate_mfe \
  --epochs 25 \
  --output_dir outputs/stad_residual_idw \
  --resume_stad_checkpoint outputs/stad_residual_idw/last_checkpoint.pth \
  --resume_optimizer
```

---

## Joint multi-dataset training (`train_joint.py`)

Data comes from `preprocessing/` (see [preprocessing/README.md](../preprocessing/README.md)); the tree is read through `dataset/pt_joint_data.py`.

```bash
python res_stad/train_joint.py mae  --pt_root $PT --out runs/mae  --epochs 100 --batch_size 32 --lr 2e-4 --resume
python res_stad/train_joint.py stad --pt_root $PT --mae runs/mae/best.pt --out runs/stad --epochs 50 --ratios 4 8 --resume
python res_stad/train_joint.py eval --pt_root $PT --ckpt runs/stad/best.pt --split test --datasets srm --ratios 4 8
```

**Validation.** Masks (MAE) and sampling noise (STAD) are seeded (`--val_seed`), so validation numbers are comparable across epochs.
MAE reports, per dataset: masked-token MSE next to the *predict-zero* reference (the data has unit scale, so predict-zero is about 1; a
useful model is well below it) and the Pearson correlation on fully hidden channels (`pcc_full`), which is the super-resolution case.
STAD reports, per dataset, PCC / NMSE of the model and of the IDW anchor and the gain over IDW. `best.pt` is chosen on the dataset-averaged
MAE loss (lower) / dataset-averaged STAD PCC (higher). `--val_batches` caps validation batches per dataset (default: all for MAE, 25 for STAD).

**Logs** (in `--out`): `train.log` (text), `metrics.jsonl` (kinds `train` every `--log_every` steps, `val` and `epoch` per epoch; load with
`pandas.read_json(path, lines=True)`; `train` records also carry `steps_per_s` and `gpu_mem_gb`), `runs.jsonl` (git commit, device, full arguments of every start / restart). `--wandb PROJECT` also logs to
wandb (needs `wandb login`; a wandb failure never stops training).

**Checkpoints and resume.** `best.pt` (weights + args, what `--mae` and `--ckpt` read) and `last.pt` (full training state, atomically written
every `--ckpt_steps` steps and at each epoch end). Add `--resume` to any command line to continue from `<out>/last.pt` (a fresh run starts if
there is none, so one SLURM script can serve both the first start and every restart); `--resume_from PATH` picks a specific file.
Weights, optimizer, LR schedule, step counter, best score and all RNG streams are restored; the resumed run is bit-identical to an uninterrupted
one (checked on CPU for epoch-boundary, mid-epoch and repeated interruptions). Model-structure flags come from the checkpoint; `--epochs` may be raised.
`--stop_after_steps N` saves and exits at step N (for testing resume).

**Batch size.** One item is one 4 s window with all its channels (32-64 channels x 32 tokens), so a batch of 32 is about 65,000 tokens. An "epoch" is
`len(train set) // batch_size` random batches, so the number of windows per epoch is the same for any batch size and only the number of optimizer steps changes.
Measured on the real pipeline (MAE, PhysioNet = 64 channels, one shared H200, 150 steps each):

| `--batch_size` | windows/s | peak GPU memory | training time per epoch (168,535 windows) |
|---|---|---|---|
| 8 (default) | 411 | 1.0 GB | 6.8 min |
| **32** | **869** | **3.6 GB** | **3.2 min** |
| 64 | 960 | 6.9 GB | 2.9 min |
| 128 | 985 | 13.6 GB | 2.9 min |

Throughput saturates from about 64 (the GPU is the limit, not the loader), so 32 gets about 88% of the gain with more steps per epoch. The MAE was trained at
batch 32 with `--lr 2e-4` (square-root scaling of the batch-8 rate of 1e-4; a judgement, not tuned). Speeds on this server vary a lot with other users' load
(the same MAE run went from 4 to about 25 minutes per epoch).

**Long jobs.** The server can kill a long job from outside (the MAE run was stopped at epoch 82 with no error in the log). Run in tmux and keep the exit status, then re-run the same command with `--resume`:
```bash
tmux new-session -d -s resstad_mae 'cd /path/to/repo && OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=1 python res_stad/train_joint.py mae ... --resume 2>&1 | tee -a mae.console.log; echo "exit status: ${PIPESTATUS[0]}"; read'
```
`OMP_NUM_THREADS=8` stops PyTorch from fanning out to every core while the 45 GB tree is loaded.

**Schedule.** Cosine with `--warmup_steps` (default 500) down to `--min_lr_ratio` (0.1) of `--lr`; `--sched const` restores a constant rate.
Training MFE is quadratic in window length: at 256 Hz (1024 samples) it costs about 4x the 128 Hz figure.

### Reference result: joint MAE on the 256 Hz tree

Trained 81 of 100 planned epochs (batch 32, lr 2e-4, cosine); the run was killed by the server and the converged `best.pt` (epoch 80) is used as the frozen
STAD backbone. `val loss` is the masked-token MSE (a validation number on a 2x masking task: it is not a test result and not comparable with the IDW baselines).

| | val loss | % of predict-zero | `pcc_full` |
|---|---|---|---|
| DEAP | 0.376 | 20% | 0.857 |
| PhysioNet | 0.296 | 20% | 0.866 |
| SEED-IV | 0.185 | 13% | 0.914 |
| THINGS-EEG2 | 0.181 | 11% | 0.940 |
| **mean (epoch 80)** | **0.2596** | **16%** | **0.894** |

Validation loss improved by only 0.011 between epochs 30 and 81 and `pcc_full` has been flat at about 0.893 since epoch 30, while train loss kept falling
(the train/val gap grew from 0.055 to 0.068), i.e. the MAE had converged. The all-tokens-visible autoencoder ceiling, which bounds STAD, has not been measured yet.
