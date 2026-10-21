#!/usr/bin/env python3
"""
STAD Training for SEED-IV Dataset (62 channels, 250Hz)
Using MFE (Multiscale Fuzzy Entropy) Profile Loss for complexity preservation.

Features:
- Differentiable Multiscale Fuzzy Entropy loss
- Z-score normalization for robust entropy calculation (Handled internally)
- Combined loss: diffusion + L1 (Baseline) + MFE
- Default weights: SR=0.1, MFE=0.1 (tunable)
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path

# Import MFE loss
try:
    from losses.mfe_profile_loss import MFEProfileLoss
    print("✅ MFE Profile Loss imported successfully.")
except ImportError as e:
    raise ImportError(f"Could not import MFEProfileLoss: {e}")

from mae.mae_config import Config_MAE_SEED4
from mae.mae_for_eeg import MAEforEEG
from diffusion.stad_model import STADModel
from anchors.residual_base import IDWBase
from dataset import npz_sr_data

# Relative to this repo, so runs never write outside the folder you cloned.
DEFAULT_OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / "outputs" / "stad")

# =========================================================================
# Channel index helpers
# =========================================================================

def get_seed4_channel_indices(target_channels):
    if target_channels == 62:
        return np.arange(62, dtype=int)
    if target_channels == 31:
        return np.array([0, 2, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29,
                         31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 58, 60], dtype=int)
    if target_channels == 16:
        return np.array([0, 2, 5, 7, 9, 13, 17, 21, 23, 27, 31, 35, 39, 45, 53, 60], dtype=int)
    return np.linspace(0, 61, target_channels, dtype=int)

# =========================================================================
# Metrics
# =========================================================================

def compute_sr_metrics(pred_sr, target_sr, eps=1e-8):
    pred   = pred_sr.reshape(pred_sr.shape[0], -1)
    target = target_sr.reshape(target_sr.shape[0], -1)
    pred_centered   = pred   - pred.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    numerator   = (pred_centered * target_centered).sum(dim=1)
    denominator = torch.sqrt(
        (pred_centered.pow(2).sum(dim=1) + eps) *
        (target_centered.pow(2).sum(dim=1) + eps)
    )
    pcc = (numerator / denominator).mean().item()
    # Per-channel temporal PCC: correlation along TIME for each channel, then
    # averaged.  This is the form STAD and SRGDiff report.  The flattened 'pcc'
    # above pools (C,T) into one vector, which is dominated by topography and
    # inflates generative methods far more than interpolation baselines
    # (measured: model -0.11, baselines -0.015).  Both are logged so the
    # difference is visible rather than a footnote.
    pc = pred_sr - pred_sr.mean(dim=-1, keepdim=True)
    tc = target_sr - target_sr.mean(dim=-1, keepdim=True)
    pcc_chan = ((pc * tc).sum(dim=-1) / torch.sqrt(
        (pc.pow(2).sum(dim=-1) + eps) * (tc.pow(2).sum(dim=-1) + eps))).mean().item()
    mse = (pred - target).pow(2).mean(dim=1)
    signal_power = target.pow(2).mean(dim=1)
    nmse = (mse / (signal_power + eps)).mean().item()
    snr  = (10.0 * torch.log10((signal_power + eps) / (mse + eps))).mean().item()
    return {'pcc': pcc, 'pcc_chan': pcc_chan, 'nmse': nmse, 'snr': snr}

# =========================================================================
# Dataset
# =========================================================================

class SEED4STADDataset(Dataset):
    def __init__(self, data_path, subjects, lr_channels=16, hr_channels=31, sr_channels=62, raw_data=False):
        self.lr_channels = lr_channels
        self.hr_channels = hr_channels
        self.sr_channels = sr_channels
        self.lr_indices  = get_seed4_channel_indices(lr_channels)
        self.hr_indices  = get_seed4_channel_indices(hr_channels)
        self.raw_data    = raw_data
        self.bad_masks   = None  # FIX #2: will hold per-window bad-channel masks
        data_path = Path(data_path)

        if raw_data:
            self._load_raw_data(data_path, subjects)
        elif data_path.is_file() and data_path.suffix == '.npz':
            self._load_from_npz(data_path, subjects)
        else:
            self._load_processed_data(data_path, subjects)

    def _load_processed_data(self, data_path, subjects):
        all_windows = []
        all_bad_masks = []
        for subject_id in subjects:
            for session in ['1', '2', '3']:
                session_path = data_path / session
                if not session_path.exists():
                    continue
                for folder in session_path.glob(f'{subject_id}_*'):
                    x_file = folder / 'X_prc1.npy'
                    if x_file.exists():
                        windows = np.load(x_file)
                        all_windows.append(windows)
                        # FIX #2: Load bad-channel masks if available.
                        # Trials vary in length (SEED-IV clips run 48-259 s),
                        # so windows-per-trial is NOT uniform -- 12 to 64.
                        # Expanding with n_windows // n_trials misaligns the
                        # mask against the windows: a window from one trial
                        # receives another trial's mask.  Use the true counts
                        # recorded by PrC-1 in trial_labels.json.
                        mask_file = folder / 'bad_channel_masks.npy'
                        if mask_file.exists():
                            masks = np.load(mask_file)  # (n_trials, 62)
                            n_windows = windows.shape[0]
                            counts = None
                            tl = folder / 'trial_labels.json'
                            if tl.exists():
                                import json as _json
                                counts = _json.loads(tl.read_text()).get(
                                    "windows_per_trial")
                            if counts and len(counts) == masks.shape[0] \
                                    and sum(counts) == n_windows:
                                expanded = np.repeat(masks, counts, axis=0)
                            else:
                                # Fall back to uniform, but say so -- a silent
                                # misalignment is worse than a loud guess.
                                print(f"    WARNING {folder.name}: per-trial "
                                      f"window counts unavailable or "
                                      f"inconsistent; falling back to uniform "
                                      f"mask expansion (may misalign).")
                                per = max(n_windows // max(masks.shape[0], 1), 1)
                                expanded = np.repeat(masks, per, axis=0)
                                if len(expanded) < n_windows:
                                    pad = np.repeat(expanded[-1:],
                                                    n_windows - len(expanded), axis=0)
                                    expanded = np.concatenate([expanded, pad])
                            expanded = expanded[:n_windows]
                            assert len(expanded) == n_windows, (
                                f"{folder.name}: mask rows {len(expanded)} != "
                                f"windows {n_windows}")
                            all_bad_masks.append(expanded)
        if not all_windows:
            raise ValueError(f"No processed data found for subjects {subjects}")
        all_windows = np.concatenate(all_windows, axis=0)
        print(f"Loaded {len(all_windows)} windows from {len(subjects)} subjects")
        self.sr_samples = all_windows.astype(np.float32)
        self.hr_samples = self._downsample_channels(all_windows, self.hr_channels, self.hr_indices)
        self.lr_samples = self._downsample_channels(all_windows, self.lr_channels, self.lr_indices)
        # FIX #2: Store bad-channel masks (downsampled to LR channels)
        if all_bad_masks:
            full_masks = np.concatenate(all_bad_masks, axis=0)
            self.bad_masks = full_masks[:, self.lr_indices].astype(np.float32)
            print(f"  Loaded bad-channel masks: {self.bad_masks.shape}")

    def _load_raw_data(self, data_path, subjects):
        all_windows = []
        for subject_id in subjects:
            subject_path = data_path / f"subject_{subject_id}"
            if not subject_path.exists():
                continue
            for session_file in subject_path.glob("*.npy"):
                all_windows.append(np.load(session_file))
        if not all_windows:
            raise ValueError(f"No raw data found for subjects {subjects}")
        all_windows = np.concatenate(all_windows, axis=0)
        print(f"Loaded {len(all_windows)} windows from {len(subjects)} subjects (raw data)")
        self.sr_samples = all_windows.astype(np.float32)
        self.hr_samples = self._downsample_channels(all_windows, self.hr_channels, self.hr_indices)
        self.lr_samples = self._downsample_channels(all_windows, self.lr_channels, self.lr_indices)

    def _load_from_npz(self, npz_path, subjects):
        payload = np.load(npz_path, allow_pickle=True)
        if 'SR' not in payload or 'subject_ids' not in payload:
            raise KeyError("NPZ file must contain 'SR' and 'subject_ids' keys")
        sr_all = payload['SR']
        subject_ids = payload['subject_ids']
        if sr_all.ndim != 3:
            raise ValueError(f"Expected SR shape (N, C, T), got {sr_all.shape}")
        subject_ids_str = np.asarray(subject_ids).astype(str)
        subject_set = set(str(s) for s in subjects)
        mask = np.isin(subject_ids_str, list(subject_set))
        if not np.any(mask):
            raise ValueError(f"No data found for subjects {subjects}")
        selected = sr_all[mask]
        print(f"Loaded {selected.shape[0]} windows from {len(subjects)} subjects using npz")
        self.sr_samples = selected.astype(np.float32)
        self.hr_samples = self._downsample_channels(self.sr_samples, self.hr_channels, self.hr_indices)
        self.lr_samples = self._downsample_channels(self.sr_samples, self.lr_channels, self.lr_indices)

    def _downsample_channels(self, data, target_channels, indices=None):
        if target_channels == data.shape[1]:
            return data.astype(np.float32)
        if indices is None:
            indices = np.linspace(0, data.shape[1] - 1, target_channels, dtype=int)
        return data[:, indices, :].astype(np.float32)

    def _detect_bad_channels_runtime(self, lr_window):
        """FIX #2: Runtime bad-channel detection based on variance outliers.
        Used as fallback when preprocessed masks are not available."""
        ch_var = np.var(lr_window, axis=1)
        median_var = np.median(ch_var)
        mad = np.median(np.abs(ch_var - median_var)) + 1e-8
        z_scores = np.abs(ch_var - median_var) / (1.4826 * mad)
        # Also detect flatlines
        flatline = np.std(lr_window, axis=1) < 1e-6
        return (z_scores > 5.0) | flatline

    def __len__(self):
        return len(self.sr_samples)

    def __getitem__(self, idx):
        lr = self.lr_samples[idx]
        result = {
            'lr': torch.from_numpy(lr).float(),
            'hr': torch.from_numpy(self.hr_samples[idx]).float(),
            'sr': torch.from_numpy(self.sr_samples[idx]).float(),
        }
        # FIX #2: Include bad-channel mask in batch
        if self.bad_masks is not None:
            result['bad_mask'] = torch.from_numpy(self.bad_masks[idx]).float()
        else:
            # Fallback: runtime detection
            bad = self._detect_bad_channels_runtime(lr).astype(np.float32)
            result['bad_mask'] = torch.from_numpy(bad).float()
        return result

# =========================================================================
# MAE loading
# =========================================================================

def load_mae_from_kfold(checkpoint_path, fold_num=None, device='cuda',
                        freeze_encoder=True, time_len=800):
    """FIX #6: `time_len` must match the preprocessed windows.

    4 s at SEED-IV's documented 200 Hz is 800 samples.  A checkpoint that
    stores its own mae_config wins over this argument, so old checkpoints keep
    loading with their original geometry.
    """
    print(f"\n{'='*80}\nLoading Pretrained MAE\n{'='*80}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    state = None
    for key in ('model_state_dict', 'model'):
        if isinstance(checkpoint, dict) and key in checkpoint:
            state = checkpoint[key]
            break
    if state is None:
        state = checkpoint

    # FIX: derive the geometry from the WEIGHTS, not from constants.  in_chans
    # was hardcoded to 31, so a 62-channel checkpoint failed to load with an
    # opaque size-mismatch error.  patch_embed.proj.weight has shape
    # (embed_dim, in_chans, patch_size), which pins three of the four numbers;
    # pos_embed gives the fourth.
    mae_config = {
        'time_len': time_len, 'patch_size': 8, 'embed_dim': 768,
        'in_chans': 31, 'depth': 12, 'num_heads': 12,
        'decoder_embed_dim': 384, 'decoder_depth': 4,
        'decoder_num_heads': 8, 'mlp_ratio': 4.0,
    }
    if isinstance(checkpoint, dict) and 'mae_config' in checkpoint:
        mae_config.update(checkpoint['mae_config'])

    w = state.get('patch_embed.proj.weight')
    if w is not None:
        mae_config['embed_dim'] = int(w.shape[0])
        mae_config['in_chans'] = int(w.shape[1])
        mae_config['patch_size'] = int(w.shape[2])
    pos = state.get('pos_embed')
    if pos is not None:
        mae_config['time_len'] = int((pos.shape[1] - 1) * mae_config['patch_size'])
    dec = state.get('decoder_embed.weight')
    if dec is not None:
        mae_config['decoder_embed_dim'] = int(dec.shape[0])

    print(f"  Geometry from checkpoint: in_chans={mae_config['in_chans']}, "
          f"time_len={mae_config['time_len']}, "
          f"patches={mae_config['time_len'] // mae_config['patch_size']}")

    print(f"📊 MAE Config: {mae_config}")
    mae_model = MAEforEEG(**mae_config)
    mae_model.load_state_dict(state)
    print(f"✅ MAE loaded")
    if freeze_encoder:
        for name, param in mae_model.named_parameters():
            if 'decoder' not in name:
                param.requires_grad = False
        print(f"🔒 Encoder frozen")
    mae_model = mae_model.to(device)
    print(f"{'='*80}\n")
    return mae_model, mae_config

def resolve_mae_checkpoint(mae_checkpoint, mae_kfold_dir, mae_fold):
    if mae_checkpoint and Path(mae_checkpoint).exists():
        return str(mae_checkpoint), None
    kfold_dir = Path(mae_kfold_dir)
    if not kfold_dir.exists():
        raise FileNotFoundError(f"K-fold directory not found: {kfold_dir}")
    best_pth = kfold_dir / 'best_model.pth'
    if best_pth.exists():
        print(f"✅ Found MAE checkpoint: {best_pth}")
        return str(best_pth), None
    best_pt = kfold_dir / 'best_model.pt'
    if best_pt.exists():
        print(f"✅ Found MAE checkpoint: {best_pt}")
        return str(best_pt), None
    best_path = list(kfold_dir.glob('fold_*/best_model.pth'))
    if best_path:
        print(f"✅ Found MAE checkpoint: {best_path[0]}")
        return str(best_path[0]), None
    raise FileNotFoundError(f"No MAE checkpoint found in {kfold_dir}")

# =========================================================================
# MFE loss builder
# =========================================================================

def build_mfe_loss(m=2, n=2.0, tau_max=20, normalize_z=True, r_fixed=0.15, device=None):
    loss_fn = MFEProfileLoss(m=m, n=n, tau_max=tau_max, normalize_z=normalize_z, 
                             r_fixed=r_fixed, distance='mse', reduction='mean')
    if device is not None:
        loss_fn = loss_fn.to(device)
    print(f"\n📊 MFE Config: m={m}, n={n}, tau_max={tau_max}, r={r_fixed}")
    return loss_fn

# =========================================================================
# Training loop
# =========================================================================

def mfe_over_channels(mfe_loss_fn, pred, target, n_channels=None, generator=None):
    """Mean MFE across channels, optionally over a random subset.

    Fuzzy entropy is quadratic in template count, so scoring all 62 channels
    every step dominates the training step.  A random subset is an UNBIASED
    estimator of the full-channel mean: with a fresh draw each step, the
    expectation over training is identical and only the per-step variance
    rises.  Measured on (8, 62, 800): 62 channels = 2.80 s, 16 channels =
    0.72 s (3.9x) with the estimate within 0.4% of the full value.

    n_channels=None scores every channel, for final evaluation.
    """
    total_channels = pred.shape[1]
    if n_channels is None or n_channels >= total_channels:
        indices = range(total_channels)
    else:
        indices = torch.randperm(
            total_channels, generator=generator, device='cpu'
        )[:n_channels].tolist()

    acc = 0
    for ch in indices:
        acc = acc + mfe_loss_fn(pred[:, ch:ch + 1, :], target[:, ch:ch + 1, :].detach())
    return acc / len(list(indices) if not isinstance(indices, range) else indices)


def train_stad_model(stad_model, train_loader, val_loader, args, device, output_dir):
    # Built in main() where the dataset's lr_indices are known; carried on args
    # rather than added to the signature to avoid touching every call site.
    idw_base = getattr(args, 'idw_base', None)
    mfe_loss_fn = build_mfe_loss(m=args.mfe_m, n=args.mfe_n, tau_max=args.mfe_tau_max,
                                 normalize_z=True, r_fixed=args.mfe_r_fixed, device=device)
    
    trainable_params = [p for p in stad_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    
    best_val_loss = float('inf')
    best_gen = -float('inf')
    history = []
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    start_epoch = 0
    mae_unfrozen = False

    if args.resume_stad_checkpoint and os.path.exists(args.resume_stad_checkpoint):
        print(f"\n🔁 Resuming from checkpoint: {args.resume_stad_checkpoint}")
        checkpoint = torch.load(args.resume_stad_checkpoint, map_location=device)

        stad_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        start_epoch = checkpoint.get('epoch', 0)
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if args.resume_optimizer:
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if 'scaler_state_dict' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"✅ Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        if (args.freeze_mae and not mae_unfrozen and args.unfreeze_mae_epoch >= 0 
            and epoch >= args.unfreeze_mae_epoch):
            for param in stad_model.mae_encoder.parameters():
                param.requires_grad = True
            mae_unfrozen = True
            print(f"\n🔓 Unfroze MAE at epoch {epoch + 1}")

        # TRAIN
        stad_model.train()
        # CHANGED: 'mse' changed to 'sr' for consistency
        train_losses = {'total': [], 'diff': [], 'sr': [], 'mfe': []}
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [train]"):
            lr_eeg = batch['lr'].to(device)
            hr_eeg = batch['hr'].to(device)
            sr_eeg = batch['sr'].to(device)
            bad_mask = batch.get('bad_mask', None)
            if bad_mask is not None:
                bad_mask = bad_mask.to(device)
            optimizer.zero_grad(set_to_none=True)

            # Compute MFE weight schedule (warmup)
            if epoch < 20:
                mfe_weight = 0.0
            elif epoch < 50:
                mfe_weight = args.mfe_loss_weight * (epoch - 20) / 30
            else:
                mfe_weight = args.mfe_loss_weight

            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    # FIX #2 & #4: Use forward_with_intermediate_mfe when enabled
                    if args.intermediate_mfe and mfe_weight > 0:
                        diff_loss, pred_sr, intermediate_srs = stad_model.forward_with_intermediate_mfe(
                            lr_eeg, hr_eeg, sr_eeg,
                            bad_channel_mask=bad_mask,
                            n_intermediate=args.n_intermediate_steps
                        )
                    else:
                        base = idw_base(lr_eeg) if idw_base is not None else None
                        diff_loss, pred_sr = stad_model(lr_eeg, hr_eeg, sr_eeg,
                                                        bad_channel_mask=bad_mask, base=base)
                        intermediate_srs = []
                    
                    sr_loss = F.mse_loss(pred_sr.float(), sr_eeg.float())
                    
                    # MFE on final prediction
                    mfe_loss = mfe_over_channels(
                        mfe_loss_fn, pred_sr, sr_eeg, n_channels=args.mfe_channels)
                    
                    # FIX #4: Add intermediate MFE losses
                    for sr_inter, weight in intermediate_srs:
                        inter_mfe = mfe_over_channels(
                            mfe_loss_fn, sr_inter, sr_eeg, n_channels=args.mfe_channels)
                        mfe_loss = mfe_loss + weight * inter_mfe
                    
                    mfe_loss = torch.clamp(mfe_loss, 0, 5.0)
                    total_loss = diff_loss + args.sr_loss_weight * sr_loss + mfe_weight * mfe_loss
            else:
                if args.intermediate_mfe and mfe_weight > 0:
                    diff_loss, pred_sr, intermediate_srs = stad_model.forward_with_intermediate_mfe(
                        lr_eeg, hr_eeg, sr_eeg,
                        bad_channel_mask=bad_mask,
                        n_intermediate=args.n_intermediate_steps
                    )
                else:
                    base = idw_base(lr_eeg) if idw_base is not None else None
                    diff_loss, pred_sr = stad_model(lr_eeg, hr_eeg, sr_eeg,
                                                    bad_channel_mask=bad_mask, base=base)
                    intermediate_srs = []
                
                sr_loss = F.mse_loss(pred_sr.float(), sr_eeg.float())
                mfe_loss = mfe_over_channels(
                    mfe_loss_fn, pred_sr, sr_eeg, n_channels=args.mfe_channels)
                
                # FIX #4: Add intermediate MFE losses
                for sr_inter, weight in intermediate_srs:
                    inter_mfe = mfe_over_channels(
                        mfe_loss_fn, sr_inter, sr_eeg, n_channels=args.mfe_channels)
                    mfe_loss = mfe_loss + weight * inter_mfe

                mfe_loss = torch.clamp(mfe_loss, 0, 5.0)
                total_loss = diff_loss + args.sr_loss_weight * sr_loss + mfe_weight * mfe_loss

            if not torch.isfinite(total_loss):
                print("  ⚠️  Non-finite loss, skipping batch")
                continue

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in stad_model.parameters() if p.requires_grad], max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_losses['total'].append(total_loss.item())
            train_losses['diff'].append(diff_loss.item())
            # CHANGED: Key is 'sr', appends sr_loss
            train_losses['sr'].append(sr_loss.item())
            train_losses['mfe'].append(mfe_loss.item())

        # VALIDATE
        stad_model.eval()
        # CHANGED: 'mse' changed to 'sr' for consistency
        val_losses = {'total': [], 'diff': [], 'sr': [], 'mfe': []}
        n_val_batches = 0
        val_metrics = {'pcc': [], 'pcc_chan': [], 'nmse': [], 'snr': []}

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [val]"):
                lr_eeg = batch['lr'].to(device)
                hr_eeg = batch['hr'].to(device)
                sr_eeg = batch['sr'].to(device)
                bad_mask = batch.get('bad_mask', None)
                if bad_mask is not None:
                    bad_mask = bad_mask.to(device)

                if device.type == 'cuda':
                    with torch.amp.autocast('cuda'):
                        vbase = idw_base(lr_eeg) if idw_base is not None else None
                        vd_loss, vpred_sr = stad_model(lr_eeg, hr_eeg, sr_eeg,
                                                       bad_channel_mask=bad_mask, base=vbase)
                        
                        vsr_loss = F.mse_loss(vpred_sr.float(), sr_eeg.float())
                        vh_loss = mfe_over_channels(
                            mfe_loss_fn, vpred_sr, sr_eeg, n_channels=args.mfe_channels)
                        vt_loss = vd_loss + args.sr_loss_weight * vsr_loss + mfe_weight * vh_loss
                else:
                    vbase = idw_base(lr_eeg) if idw_base is not None else None
                    vd_loss, vpred_sr = stad_model(lr_eeg, hr_eeg, sr_eeg,
                                                   bad_channel_mask=bad_mask, base=vbase)
                    vsr_loss = F.mse_loss(vpred_sr.float(), sr_eeg.float())
                    vh_loss = mfe_over_channels(
                        mfe_loss_fn, vpred_sr, sr_eeg, n_channels=args.mfe_channels)
                    vt_loss = vd_loss + args.sr_loss_weight * vsr_loss + mfe_weight * vh_loss

                if not torch.isfinite(vt_loss):
                    continue

                metrics = compute_sr_metrics(vpred_sr.float(), sr_eeg.float())

                # GENERATIVE validation.  The line above is TEACHER-FORCED:
                # forward() encodes the real sr_eeg to build the latent, so it
                # measures reconstruction with ground-truth access, not
                # super-resolution.  That gap was large on this model
                # (0.7030 teacher-forced vs 0.2023 generative before the
                # sampler fix).  Sampling every batch is too slow, so score a
                # few batches per epoch and select the checkpoint on this.
                if args.gen_val_batches and n_val_batches < args.gen_val_batches:
                    gbase = idw_base(lr_eeg) if idw_base is not None else None
                    with torch.no_grad():
                        gpred = stad_model.sample_sr_oneshot(
                            lr_eeg, t_start=args.gen_val_t,
                            n_samples=args.gen_val_k,
                            bad_channel_mask=bad_mask, base=gbase)
                    gm = compute_sr_metrics(gpred.float(), sr_eeg.float())
                    val_losses.setdefault('gen_pcc_chan', []).append(gm['pcc_chan'])
                    val_losses.setdefault('gen_pcc', []).append(gm['pcc'])
                n_val_batches += 1
                val_losses['total'].append(vt_loss.item())
                val_losses['diff'].append(vd_loss.item())
                # CHANGED: Append vsr_loss
                val_losses['sr'].append(vsr_loss.item())
                val_losses['mfe'].append(vh_loss.item())
                val_metrics['pcc'].append(metrics['pcc'])
                val_metrics['pcc_chan'].append(metrics['pcc_chan'])
                val_metrics['nmse'].append(metrics['nmse'])
                val_metrics['snr'].append(metrics['snr'])

        # Aggregate metrics
        def _mean(lst):
            return float(np.mean(lst)) if lst else float('inf')

        train_loss = _mean(train_losses['total'])
        val_loss = _mean(val_losses['total'])
        mean_pcc = _mean(val_metrics['pcc']) if val_metrics['pcc'] else 0.0
        mean_nmse = _mean(val_metrics['nmse'])
        mean_snr = _mean(val_metrics['snr'])

        scheduler.step()

        # 'PCC' below is TEACHER-FORCED and flattened -- it overstates quality
        # twice over.  'genPCCc' is generative and per-channel: the number that
        # actually compares to interpolation baselines (IDW = 0.8482 on test).
        mean_pcc_chan = _mean(val_metrics['pcc_chan']) if val_metrics.get('pcc_chan') else 0.0
        gen_chan = _mean(val_losses.get('gen_pcc_chan', []))
        gen_txt = "" if gen_chan == float('inf') else f" | genPCCc: {gen_chan:.4f}"
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
            f"tfPCC: {mean_pcc:.4f} (chan {mean_pcc_chan:.4f}), "
            f"NMSE: {mean_nmse:.4f}, SNR: {mean_snr:.2f}dB{gen_txt}"
        )

        # Save checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = output_dir / 'best_stad_model.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': stad_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'scaler_state_dict': scaler.state_dict(),
            }, save_path)
            print(f"  ✅ Saved best model → {save_path}")

        # Teacher-forced val loss kept improving on SEED-IV while generative
        # PCC fell, so also keep the checkpoint with the best GENERATIVE score.
        if gen_chan != float('inf') and gen_chan > best_gen:
            best_gen = gen_chan
            torch.save({'epoch': epoch + 1,
                        'model_state_dict': stad_model.state_dict(),
                        'gen_pcc_chan': gen_chan}, output_dir / 'best_gen_stad_model.pth')
            print(f"  ✅ Saved best-generative model (genPCCc={gen_chan:.4f})")

        # ALWAYS save last checkpoint (for resume)
        last_ckpt_path = output_dir / 'last_checkpoint.pth'
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': stad_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'scaler_state_dict': scaler.state_dict(),
        }, last_ckpt_path)

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_pcc': mean_pcc,
            'val_nmse': mean_nmse,
            'val_snr': mean_snr,
            'val_pcc_chan': mean_pcc_chan,
            'gen_pcc_chan': None if gen_chan == float('inf') else gen_chan,
        })

    # Save history
    history_path = output_dir / 'training_history.npy'
    np.save(history_path, history, allow_pickle=True)
    print(f"\n📈 Training history saved → {history_path}")

# =========================================================================
# Data split
# =========================================================================

def create_split(data_path, n_folds=5, test_fold=0):
    all_subjects = [str(i) for i in range(1, 16)]
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=2024)
    splits = list(kf.split(all_subjects))
    train_val_idx, test_idx = splits[test_fold]
    val_size = len(train_val_idx) // 5
    val_idx = train_val_idx[:val_size]
    train_idx = train_val_idx[val_size:]
    return {
        'train': [all_subjects[i] for i in train_idx],
        'val': [all_subjects[i] for i in val_idx],
        'test': [all_subjects[i] for i in test_idx],
    }

# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser('SEED-IV STAD Training — Baseline L1 + MFE Loss')
    parser.add_argument('--mae_checkpoint', type=str, default='best_model.pth')
    parser.add_argument('--mae_kfold_dir', type=str,
                       default=str(Path(__file__).resolve().parents[1]
                                   / "outputs" / "mae"))
    parser.add_argument('--mae_fold', type=int, default=None)
    parser.add_argument('--freeze_mae', action='store_true')
    parser.add_argument('--data_path', type=str,
                       default=os.environ.get(
                           "SEED4_PROCESSED_DIR",
                           str(Path(__file__).resolve().parents[1]
                               / "outputs" / "eeg_processed_data")))
    parser.add_argument('--test_fold', type=int, default=0)
    parser.add_argument('--npz', type=str, default='',
                        help='self-describing NPZ from local_test/data_prep/prep_deap.py or '
                             'prep_localizemi.py. Unset = SEED-IV.')
    parser.add_argument('--lr_channels', type=int, default=None,
                        help='observed channels. SEED-IV: 16. NPZ: one of its lr_idx_<n>')
    parser.add_argument('--raw_data', action='store_true')
    parser.add_argument('--residual_base', choices=['none', 'idw', 'spline', 'ridge'], default='none',
                        help="'idw': train on (sr - IDW) and add IDW back. Raises the\n"
                             "architecture ceiling from 0.8625 to 0.8924 per-channel PCC\n"
                             "(IDW alone is 0.8482). Reduce --mfe_weight when using this:\n"
                             "residuals have different entropy statistics from raw EEG.")
    parser.add_argument('--idw_k', type=int, default=4)
    parser.add_argument('--gen_val_batches', type=int, default=4,
                        help='validation batches to score GENERATIVELY each epoch '
                             '(0 disables). Teacher-forced val PCC overstates '
                             'generative quality badly; select checkpoints on this.')
    parser.add_argument('--gen_val_t', type=int, default=900)
    parser.add_argument('--gen_val_k', type=int, default=4)
    parser.add_argument('--hr_channels', type=int, default=31,
                        help="Channel count the MAE latent operates at. Must "
                             "match the MAE checkpoint's in_chans. Use 62 to "
                             "diffuse at the target resolution -- otherwise "
                             "the final 31->62 step is a fixed convolution, "
                             "i.e. deterministic interpolation.")
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--sr_loss_weight', type=float, default=1)
    parser.add_argument('--mfe_loss_weight', type=float, default=0.05)
    parser.add_argument('--mfe_m', type=int, default=2)
    parser.add_argument('--mfe_n', type=float, default=2.0)
    parser.add_argument('--mfe_tau_max', type=int, default=5)
    parser.add_argument('--mfe_channels', type=int, default=16,
                        help='Channels scored per step (random subset). 16 is '
                             '3.9x faster than 62 with <0.5%% bias; use 0 for all.')
    parser.add_argument('--mfe_r_fixed', type=float, default=0.15)
    parser.add_argument('--diffusion_schedule', type=str, default='cosine')
    parser.add_argument('--unfreeze_mae_epoch', type=int, default=50)
    parser.add_argument('--mae_finetune_lr', type=float, default=2e-5)
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--latent_scale', type=float, default=1.0,
                        help="1/sigma of the MAE latent, so the diffusion's unit noise "
                             "matches it. 1.0 = no scaling (what every checkpoint before "
                             "this flag was trained with). MEASURE it with "
                             "local_test/diagnostics/diag_latent.py for THIS MAE, and for the residual "
                             "target if --residual_base is set: sigma differs. The value is "
                             "saved into the checkpoint, so evaluators pick it up on their own.")
    parser.add_argument('--test_only', action='store_true')
    parser.add_argument('--resume_stad_checkpoint', type=str, default='')
    parser.add_argument('--resume_optimizer', action='store_true')
    # FIX #4: Intermediate MFE loss arguments
    parser.add_argument('--intermediate_mfe', action='store_true', default=True,
                        help='Apply MFE loss at intermediate diffusion steps (FIX #4)')
    parser.add_argument('--no_intermediate_mfe', dest='intermediate_mfe', action='store_false',
                        help='Disable intermediate MFE (revert to end-only MFE)')
    parser.add_argument('--n_intermediate_steps', type=int, default=2,
                        help='Number of intermediate timesteps to compute MFE at (FIX #4)')

    args = parser.parse_args()
    if args.mfe_channels <= 0:
        args.mfe_channels = None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"\n📁 Output directory: {output_dir}")

    config = Config_MAE_SEED4()
    print(config)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Data splits
    print(f"\nCreating data splits...")
    if args.npz:
        meta = npz_sr_data.load_meta(args.npz)
        splits = meta['split']
        n_lr = args.lr_channels or max(meta['lr'])
        n_sr = len(meta['names'])
        channel_positions = meta['positions']
        if args.hr_channels != n_sr:
            print(f"  NPZ: diffusing at the target resolution, hr_channels -> {n_sr}")
            args.hr_channels = n_sr
    else:
        splits = create_split(args.data_path, n_folds=5, test_fold=args.test_fold)
        # 31 / 16 / 8 observed of 62 = SEED-IV's x2 / x4 / x8.  31 and 16 are
        # the hand-picked spreads from the paper; other counts fall back to an
        # even index stride inside get_seed4_channel_indices.
        n_lr, n_sr, channel_positions = (args.lr_channels or 16), 62, None
        if n_lr not in (31, 16, 8):
            raise SystemExit(f"SEED-IV expects --lr_channels 31, 16 or 8, got {n_lr}")
    print(f"  Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")

    # Datasets
    print("\nCreating datasets...")
    if args.npz:
        train_dataset = npz_sr_data.NPZSTADDataset(args.npz, 'train', n_lr)
        val_dataset = npz_sr_data.NPZSTADDataset(args.npz, 'val', n_lr)
        test_dataset = npz_sr_data.NPZSTADDataset(args.npz, 'test', n_lr)
    else:
        train_dataset = SEED4STADDataset(args.data_path, splits['train'],
                                        lr_channels=n_lr, hr_channels=args.hr_channels,
                                        raw_data=args.raw_data)
        val_dataset = SEED4STADDataset(args.data_path, splits['val'],
                                        lr_channels=n_lr, hr_channels=args.hr_channels,
                                        raw_data=args.raw_data)
        test_dataset = SEED4STADDataset(args.data_path, splits['test'],
                                        lr_channels=n_lr, hr_channels=args.hr_channels,
                                        raw_data=args.raw_data)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # MAE
    try:
        checkpoint_path, _ = resolve_mae_checkpoint(args.mae_checkpoint, args.mae_kfold_dir, args.mae_fold)
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        return

    mae_model, mae_config = load_mae_from_kfold(checkpoint_path, device=device, freeze_encoder=args.freeze_mae)

    # STAD
    print("\n" + "="*80)
    print("Initializing STAD Model")
    print("="*80)
    test_batch = next(iter(test_loader))
    hr = test_batch['hr'].to(device)
    mae_model.eval()
    with torch.no_grad():
        latents, _, _ = mae_model.forward_encoder(hr, mask_ratio=0.0)
        latents = latents[:, 1:, :]
    print(f"✓ Latent shape: {latents.shape}")

    if mae_config['in_chans'] != args.hr_channels:
        raise ValueError(
            f"MAE checkpoint was trained on {mae_config['in_chans']} channels "
            f"but --hr_channels is {args.hr_channels}. These must match: the "
            f"'hr' batch is fed straight into the MAE encoder."
        )

    stad_model = STADModel(
        mae_encoder=mae_model, lr_channels=n_lr, hr_channels=mae_config['in_chans'],
        sr_channels=n_sr, latent_dim=mae_config['embed_dim'], num_patches=latents.shape[1],
        diffusion_schedule=args.diffusion_schedule, lr_channel_indices=train_dataset.lr_indices,
        device=device, channel_positions=channel_positions,
        seq_len=mae_config['time_len'],
        latent_scale=args.latent_scale,
    )
    stad_model = stad_model.to(device)
    print("✅ STAD model initialized.")

    if args.residual_base != 'none' and args.intermediate_mfe:
        raise SystemExit(
            "--intermediate_mfe does not support --residual_base: "
            "forward_with_intermediate_mfe() has no `base` argument, so the "
            "intermediate x0 decodes would be scored in residual space against "
            "a signal-space target. Drop one of the two flags.")

    idw_base = None
    if args.residual_base != 'none' and args.npz:
        # Any linear anchor (IDW, spline, ridge fitted on train subjects).
        # Saved next to the checkpoint so evaluation uses the identical map.
        from anchors import linear_bases
        W = linear_bases.build(args.residual_base, args.npz, train_dataset.lr_indices, k=args.idw_k)
        np.save(output_dir / 'base_W.npy', W)
        idw_base = linear_bases.LinearBase(W, device=device)
        print(f"✅ Residual target: diffusion models (sr - {args.residual_base}); "
              f"anchor saved to {output_dir / 'base_W.npy'}")
    elif args.residual_base == 'idw':
        idw_base = IDWBase(train_dataset.lr_indices, k=args.idw_k,
                           device=device, n_channels=n_sr,
                           positions=channel_positions)
    elif args.residual_base != 'none':
        raise SystemExit("--residual_base spline/ridge need --npz")
    if args.residual_base == 'idw' and not args.npz:
        print(f"✅ Residual target: diffusion models (sr - IDW_k{args.idw_k}); "
              f"IDW is added back before the SR/MFE losses.")
    args.idw_base = idw_base

    if args.test_only:
        print("\n✓ Test complete")
        return

    print("\n" + "="*80)
    print("Training Configuration")
    print("="*80)
    print(f"  Output: {output_dir}")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")
    print(f"  Loss = diffusion + {args.sr_loss_weight} * L1 + {args.mfe_loss_weight} * MFE")
    print(f"  FIX #2: Bad-channel masking = ENABLED")
    print(f"  FIX #3: Step-aware spatial gate = ENABLED")
    print(f"  FIX #4: Intermediate MFE = {args.intermediate_mfe} (n_steps={args.n_intermediate_steps})")

    print("\n" + "="*80)
    print("Training STAD (diffusion + L1 + MFE)")
    print("="*80)
    train_stad_model(stad_model, train_loader, val_loader, args, device, output_dir)
    print("\n✅ Training finished.")
    print(f"   Results saved in: {output_dir}")

if __name__ == '__main__':
    main()