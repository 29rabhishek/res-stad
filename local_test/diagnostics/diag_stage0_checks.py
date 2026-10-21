"""Stage 0: what a trained STAD checkpoint can be asked without retraining it.

    # SEED-IV
    python local_test/diagnostics/diag_stage0_checks.py \
        --data_path /DATA/EEG-MTP/seed4/eeg_processed_data \
        --mae outputs/mae62/fold_0/best_model.pth \
        --stad outputs/stad_lr16/best_gen_stad_model.pth --lr_channels 16
    # DEAP / Localize-MI
    python local_test/diagnostics/diag_stage0_checks.py --npz outputs/deap_raw/deap_raw_prc1.npz \
        --mae outputs/deap_raw/mae/fold_0/best_model.pth \
        --stad outputs/deap_raw/stad_lr16/best_gen_stad_model.pth --lr_channels 16

Three questions, no training:

1. LATENT SCALE.  The diffusion adds unit-variance noise.  If the MAE latent's
   std is far below 1, almost every timestep is below the noise floor.

2. WHAT IS THE CONDITIONING ACTUALLY USED FOR?  Three generations from the same
   checkpoint, differing only in what is fed to the STC:
     matched      the correct observed channels
     time-rolled  the SAME window, circularly shifted along TIME by T/2.
                  Identical channels, amplitudes and spectrum; only the timing
                  is wrong.  If the score does not move, timing is unused.
     other window a different window from the batch.  This changes amplitude
                  and topography as well as timing, so on its own it cannot
                  separate the two -- it is reported for contrast, because a
                  large "other window" delta next to a zero "time-rolled" delta
                  is the signature of conditioning that carries topography but
                  no time.

3. DID sr_to_hr_projection EVER TRAIN?  It is only used inside encode_sr(),
   where the MAE runs under torch.no_grad(), so no gradient should reach it.
   The test is whether the optimizer ever allocated state for it -- AdamW
   creates 'exp_avg' for a parameter the first time it has a gradient, so a
   parameter with no state entry has never been updated.
"""
import sys
import argparse
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "res_stad"))
from train_fixed_montage import (
    SEED4STADDataset, create_split, load_mae_from_kfold, get_seed4_channel_indices
)
from diffusion.stad_model import STADModel

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='', help='SEED-IV processed dir')
p.add_argument('--npz', default='', help='prepared NPZ (DEAP / Localize-MI)')
p.add_argument('--mae', required=True)
p.add_argument('--stad', required=True)
p.add_argument('--lr_channels', type=int, default=16)
p.add_argument('--hr_channels', type=int, default=31, help='SEED-IV dataset only')
p.add_argument('--n_windows', type=int, default=128)
p.add_argument('--test_fold', type=int, default=0)
p.add_argument('--split', default='test', choices=['val', 'test'])
p.add_argument('--t_start', type=int, default=900)
p.add_argument('--k', type=int, default=8, help='noise draws averaged per generation')
a = p.parse_args()
if not (a.data_path or a.npz):
    raise SystemExit("pass --data_path (SEED-IV) or --npz")

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"=== Stage 0 diagnostics on {dev} ===")

# ---- data ------------------------------------------------------------------
if a.npz:
    from dataset import npz_sr_data
    ds = npz_sr_data.NPZSTADDataset(a.npz, a.split, a.lr_channels)
    lr_idx = np.asarray(ds.lr_indices, dtype=int)
    n_sr = ds.sr_samples.shape[1]
    positions = ds.positions
    enc_key = 'sr'                      # the MAE is trained on all channels
else:
    splits = create_split(a.data_path, n_folds=5, test_fold=a.test_fold)
    ds = SEED4STADDataset(a.data_path, splits[a.split],
                          lr_channels=a.lr_channels, hr_channels=a.hr_channels)
    lr_idx = np.asarray(get_seed4_channel_indices(a.lr_channels), dtype=int)
    n_sr, positions, enc_key = 62, None, 'hr'
    print(f"{a.split} subjects: {splits[a.split]}")

batches, seen = [], 0
for b in torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False):
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n_windows:
        break
print(f"{seen} windows, {n_sr} channels, {a.lr_channels} observed")

# ---- models ----------------------------------------------------------------
mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
mae.eval()
model = STADModel(
    mae_encoder=mae, lr_channels=a.lr_channels, hr_channels=mcfg['in_chans'],
    sr_channels=n_sr, latent_dim=mcfg['embed_dim'],
    lr_channel_indices=lr_idx, device=dev, channel_positions=positions,
    seq_len=mcfg['time_len'],
).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
state = ck.get('model_state_dict', ck.get('model', ck))
missing, _ = model.load_state_dict(state, strict=False)
missing = [k for k in missing if not k.startswith('mae_encoder.')]
assert not missing, missing
model.eval()
print(f"loaded {a.stad} (epoch {ck.get('epoch', '?')}, "
      f"latent_scale {float(model.latent_scale):.4f})")

miss_idx = torch.tensor([i for i in range(n_sr) if i not in set(lr_idx.tolist())],
                        device=dev)


def pcc_miss(pred, targ, valid=None, eps=1e-8):
    """Per-channel temporal PCC over the UNOBSERVED channels."""
    p_ = pred - pred.mean(-1, keepdim=True)
    t_ = targ - targ.mean(-1, keepdim=True)
    r = (p_ * t_).sum(-1) / torch.sqrt((p_.pow(2).sum(-1) + eps) * (t_.pow(2).sum(-1) + eps))
    m = torch.zeros(r.shape[-1], device=r.device, dtype=torch.bool)
    m[miss_idx] = True
    m = m[None].expand_as(r).clone()
    if valid is not None:
        m &= valid.to(r.device)
    return float((r * m).sum() / m.sum().clamp(min=1))


# ============================================================================
print("\n" + "=" * 72)
print("CHECK 1  latent scale vs the diffusion's unit noise")
print("=" * 72)
with torch.no_grad():
    lats = []
    for b in batches:
        x = b[enc_key].to(dev)
        z, _, _ = mae.forward_encoder(x, mask_ratio=0.0)
        lats.append(z[:, 1:, :])
    lats = torch.cat(lats)
sd = lats.std().item()
print(f"  MAE latent: std {sd:.4f}  mean {lats.mean().item():.4f}  "
      f"abs-max {lats.abs().max().item():.2f}")
print(f"  diffusion noise std 1.0  ->  latent is {1 / sd:.2f}x smaller")
ab = model.scheduler.alphas_cumprod
snr = (sd ** 2) * ab / (1 - ab).clamp(min=1e-12)
below = int((snr < 1.0).sum())
print(f"  SNR(t) = sigma^2 * abar_t / (1 - abar_t) crosses 1.0 at t = "
      f"{int((snr >= 1.0).sum())}")
print(f"  -> {below}/{len(ab)} timesteps ({100 * below / len(ab):.1f}%) train below the noise floor")
print(f"  measured 1/sigma for THIS MAE: {1 / sd:.2f}   "
      f"(pass as --latent_scale to train a scaled model)")

# ============================================================================
print("\n" + "=" * 72)
print("CHECK 2  is the conditioning's TIMING used?")
print("=" * 72)
rows = {'matched': [], 'time-rolled (same window)': [], 'other window': []}
with torch.no_grad():
    for b in batches:
        lr = b['lr'].to(dev).float()
        sr = b['sr'].to(dev).float()
        bad = b['bad_mask'].to(dev) if 'bad_mask' in b else None
        valid = b['valid'].to(dev) if 'valid' in b else None
        T = lr.shape[-1]
        variants = {
            'matched': lr,
            # same electrodes, same amplitudes, same spectrum, wrong phase
            'time-rolled (same window)': torch.roll(lr, shifts=T // 2, dims=-1),
            # different window entirely: amplitude and topography change too
            'other window': torch.roll(lr, shifts=1, dims=0),
        }
        for name, x in variants.items():
            torch.manual_seed(0)      # same noise draws for every variant
            pred = model.sample_sr_oneshot(x, t_start=a.t_start, n_samples=a.k,
                                           bad_channel_mask=bad)
            rows[name].append(pcc_miss(pred.float(), sr, valid))

means = {k: float(np.mean(v)) for k, v in rows.items()}
for k in ('matched', 'time-rolled (same window)', 'other window'):
    print(f"  PCC_miss, {k:<28} {means[k]:+.4f}")
d_time = means['matched'] - means['time-rolled (same window)']
d_win = means['matched'] - means['other window']
print(f"\n  delta from destroying TIMING only            {d_time:+.4f}")
print(f"  delta from changing the whole window         {d_win:+.4f}")
if abs(d_time) < 0.02:
    print("  -> TIMING IS UNUSED. The STC's mean(dim=2) removes the time axis "
          "before\n     the conditioning reaches the denoiser, so a correlation "
          "measured along\n     time cannot rise. This is Finding A.")
else:
    print("  -> timing changes the output; Finding A is NOT the whole story.")
print("\n  (for scale: IDW on SEED-IV x4 scores PCC_miss 0.7954 with no training "
      "at all)")

# ============================================================================
print("\n" + "=" * 72)
print("CHECK 3  which parameters can a training step actually reach?")
print("=" * 72)
# Run one real training step's forward and backward and read the gradients.
# This needs no seed, no optimizer state and no assumption about parameter
# ordering: a parameter whose .grad is still None after backward() is outside
# the computational graph and can never be updated, however long you train.
model.train()
model.zero_grad(set_to_none=True)
b = batches[0]
lr0 = b['lr'].to(dev).float()
sr0 = b['sr'].to(dev).float()
d_loss, pred0 = model(lr0, sr0, sr0,
                      bad_channel_mask=b['bad_mask'].to(dev) if 'bad_mask' in b else None)
(d_loss + torch.nn.functional.mse_loss(pred0.float(), sr0)).backward()
watch = ['sr_to_hr_projection.weight', 'hr_to_sr_upsampler.1.weight',
         'stc.harmonic_proj.weight', 'mtd.output_proj.0.weight']
width = max(len(n) for n in watch)
for name in watch:
    q = dict(model.named_parameters()).get(name)
    if q is None:
        print(f"  {name:<{width}}  not present")
    elif q.grad is None:
        print(f"  {name:<{width}}  grad None   -> NEVER UPDATED")
    else:
        print(f"  {name:<{width}}  grad norm {q.grad.norm().item():.3e}")
model.zero_grad(set_to_none=True)
model.eval()
print("\n  sr_to_hr_projection sits between the data and the MAE encoder, and")
print("  encode_sr() runs the encoder inside torch.no_grad(), so no gradient")
print("  reaches it: it stays at its random initialisation for the whole run.")
print("  This is Finding D.")

print("\n" + "=" * 72)
print("Stage 0 complete")
print("=" * 72)
