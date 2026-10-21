"""Global-flattened PCC vs per-channel temporal PCC.

An external audit found compute_sr_metrics() flattens (C,T) into one vector,
giving a GLOBAL spatio-temporal correlation over 62*800=49600 values.  STAD and
SRGDiff report per-channel temporal PCC averaged over channels.  Every number in
this project used the global form, so internal comparisons are consistent, but
cross-paper comparisons are NOT.  This recomputes model / spline / nearest under
both definitions so the gap can be read off directly.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 compute_sr_metrics, load_mae_from_kfold,
                                 get_seed4_channel_indices)
from diffusion.stad_model import STADModel

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='outputs/eeg_processed_data')
p.add_argument('--mae',  default='outputs/mae62/fold_0/best_model.pth')
p.add_argument('--stad', default='outputs/stad_fixed/best_stad_model.pth')
p.add_argument('--hr_channels', type=int, default=62)
p.add_argument('--n', type=int, default=256)
p.add_argument('--split', default='test', choices=['val','test'])
p.add_argument('--test_fold', type=int, default=0)
p.add_argument('--skip_spline', action='store_true', help='if mne unavailable')
a = p.parse_args()

def per_channel_pcc(pred, targ, eps=1e-8):
    """Pearson r along TIME for each channel, averaged over channels & windows."""
    p_ = pred - pred.mean(dim=-1, keepdim=True)
    t_ = targ - targ.mean(dim=-1, keepdim=True)
    num = (p_ * t_).sum(dim=-1)
    den = torch.sqrt((p_.pow(2).sum(dim=-1) + eps) * (t_.pow(2).sum(dim=-1) + eps))
    return (num / den).mean().item()

def both(pred, targ):
    m = compute_sr_metrics(pred.float(), targ.float())
    return m['pcc'], per_channel_pcc(pred.float(), targ.float()), m['nmse'], m['snr']

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
splits = create_split(a.data_path, n_folds=5, test_fold=a.test_fold)
ds = SEED4STADDataset(a.data_path, splits[a.split], hr_channels=a.hr_channels)
mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
hr0 = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))['hr'].to(dev)
with torch.no_grad():
    l0, _, _ = mae.forward_encoder(hr0, mask_ratio=0.0)
model = STADModel(mae_encoder=mae, lr_channels=16, hr_channels=mcfg['in_chans'],
                  sr_channels=62, latent_dim=mcfg['embed_dim'],
                  num_patches=l0.shape[1]-1, lr_channel_indices=ds.lr_indices,
                  device=dev).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
miss, _ = model.load_state_dict(
    ck.get('model_state_dict', ck.get('model', ck)), strict=False)
assert not [k for k in miss if not k.startswith('mae_encoder.')], miss
model.eval()

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break
lr_idx = get_seed4_channel_indices(16)
print(f"split={a.split}  subjects {splits[a.split]}  n={seen}  LR idx {list(lr_idx)}")

rows = []

# --- model, one-shot t=900 K=8 ---
acc = [[], [], [], []]
for b in batches:
    torch.manual_seed(0)
    lr, sr = b['lr'].to(dev), b['sr'].to(dev)
    with torch.no_grad():
        pred = model.sample_sr_oneshot(lr, t_start=900, n_samples=8)
    for i, v in enumerate(both(pred, sr)): acc[i].append(v)
rows.append(("diffusion one-shot (t=900,K=8)", *[float(np.mean(x)) for x in acc]))

# --- nearest electrode ---
acc = [[], [], [], []]
for b in batches:
    sr = b['sr'].to(dev)
    lrfull = sr[:, lr_idx, :]
    nn = torch.tensor(
        [int(lr_idx[np.argmin(np.abs(lr_idx - c))]) for c in range(62)], device=dev)
    pred = sr[:, nn, :]
    for i, v in enumerate(both(pred, sr)): acc[i].append(v)
rows.append(("nearest electrode", *[float(np.mean(x)) for x in acc]))

# --- spherical spline ---
if not a.skip_spline:
    try:
        import mne
        mne.set_log_level('ERROR')
        names = [f"EEG{i:03d}" for i in range(62)]
        try:
            from eegsr.datasets.seed_iv import SEED_IV_CHANNELS as names
        except Exception:
            pass
        sys.path.insert(0, '.')
        from eegsr.eegsr.baselines.interpolation import spherical_spline
        acc = [[], [], [], []]
        for b in batches:
            sr = b['sr'].to(dev)
            lrnp = sr[:, lr_idx, :].cpu().numpy()
            out = spherical_spline(lrnp, lr_idx, list(names), fs=200.0)
            pred = torch.tensor(out, device=dev, dtype=sr.dtype)
            for i, v in enumerate(both(pred, sr)): acc[i].append(v)
        rows.append(("spherical spline", *[float(np.mean(x)) for x in acc]))
    except Exception as e:
        print(f"\n[spline skipped: {type(e).__name__}: {e}]")
        print("[re-run your existing spline script and apply per_channel_pcc to it]")

print(f"\n{'method':>32} {'PCC_global':>11} {'PCC_perchan':>12} {'NMSE':>8} {'SNR':>7}")
print("-"*76)
for name, g, pc, nm, sn in rows:
    print(f"{name:>32} {g:11.4f} {pc:12.4f} {nm:8.4f} {sn:7.2f}")
print("-"*76)
print("PCC_global   = compute_sr_metrics, flattens (C,T) -- what this project used")
print("PCC_perchan  = Pearson r along time per channel, averaged -- STAD/SRGDiff form")
