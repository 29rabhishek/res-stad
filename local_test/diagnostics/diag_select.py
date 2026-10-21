"""Single-step x0 inference: t sweep + ensemble averaging.  No retraining.

Rationale: forward() trains pred_x0 in ONE algebraic step at random t and puts
the MFE/recon losses on that.  The iterative chain was never in the objective,
and empirically 1-step (0.6561) beats 50-step DDIM (0.5294).  So sweep the
single-step t, and average K independent noise draws -- variance in the
estimator should average down.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 compute_sr_metrics, load_mae_from_kfold)
from diffusion.stad_model import STADModel

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='outputs/eeg_processed_data')
p.add_argument('--mae',  default='outputs/mae62/fold_0/best_model.pth')
p.add_argument('--stad', default='outputs/stad_fixed/best_stad_model.pth')
p.add_argument('--hr_channels', type=int, default=62)
p.add_argument('--n', type=int, default=256)
p.add_argument('--test_fold', type=int, default=0)
p.add_argument('--split', default='val', choices=['val','test'])
a = p.parse_args()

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
miss, unexp = model.load_state_dict(
    ck.get('model_state_dict', ck.get('model', ck)), strict=False)
assert not [k for k in miss if not k.startswith('mae_encoder.')], miss
model.eval()
print(f"loaded epoch {ck.get('epoch','?')}  SPLIT={a.split}  subjects {splits[a.split]}")

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break
ab = model.scheduler.alphas_cumprod.to(dev)

def oneshot(t_fix, K=1, seed=0):
    """Average K independent single-step SR predictions in signal space."""
    outs = []
    for b in batches:
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
        tt = torch.full((B,), t_fix, device=dev, dtype=torch.long)
        abt = ab[tt].view(B,1,1).clamp(min=1e-8)
        acc = None
        with torch.no_grad():
            ct, cpool = model.stc(lr, cp, tt)          # cond is t-only, reuse
            for k in range(K):
                torch.manual_seed(seed + 1000*k)
                z = torch.randn(B, model.num_patches, model.latent_dim, device=dev)
                eps = model.mtd(zt=z, t_steps=tt, cond_tokens=ct, cond_pooled=cpool)
                x0 = torch.nan_to_num((z - (1-abt).sqrt()*eps)/abt.sqrt())
                x0 = x0.clamp(-10, 10)
                pred = model.decode_latent_to_sr(x0.float(), lr.float())
                acc = pred if acc is None else acc + pred
        outs.append(compute_sr_metrics((acc/K).float(), sr.float()))
    return {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}

print(f"\n--- single draw, sweep t ---")
print(f"{'t':>6} {'PCC':>8} {'NMSE':>8} {'SNR dB':>8}")
best_t, best = 999, -1
for t in [999, 950, 900, 800, 700, 600, 500, 300]:
    m = oneshot(t)
    print(f"{t:6d} {m['pcc']:8.4f} {m['nmse']:8.4f} {m['snr']:8.2f}")
    if m['pcc'] > best: best, best_t = m['pcc'], t
print(f"\nbest single-draw t = {best_t}  (PCC {best:.4f})")

print(f"\n--- ensemble of K draws at t={best_t} ---")
print(f"{'K':>6} {'PCC':>8} {'NMSE':>8} {'SNR dB':>8}")
for K in [1, 2, 4, 8, 16, 32]:
    m = oneshot(best_t, K=K)
    print(f"{K:6d} {m['pcc']:8.4f} {m['nmse']:8.4f} {m['snr']:8.2f}")
print("\nreference: nearest 0.3560 | spline 0.8044 | shipped 0.2023 | DDIM-50 0.5294")
