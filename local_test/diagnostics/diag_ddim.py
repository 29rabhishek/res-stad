"""True DDIM + x0 rescaling.  No retraining.

Established: step()'s eta=0 branch returns the DDPM posterior mean, not DDIM.
True DDIM scores 0.5294 vs 0.2023.  Remaining defect: x0_std is a stable ~2.4
while the true latent std is ~0.153 -- uniformly ~16x inflated, so clipping
destroys direction.  Rescaling should not.  Also sweeps step count, since the
1-step estimate (0.6561) still beats the 50-step chain.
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
p.add_argument('--n', type=int, default=128)
p.add_argument('--test_fold', type=int, default=0)
a = p.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
splits = create_split(a.data_path, n_folds=5, test_fold=a.test_fold)
ds = SEED4STADDataset(a.data_path, splits['test'], hr_channels=a.hr_channels)
mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
hr0 = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))['hr'].to(dev)
with torch.no_grad():
    l0, _, _ = mae.forward_encoder(hr0, mask_ratio=0.0)
model = STADModel(mae_encoder=mae, lr_channels=16, hr_channels=mcfg['in_chans'],
                  sr_channels=62, latent_dim=mcfg['embed_dim'],
                  num_patches=l0.shape[1]-1, lr_channel_indices=ds.lr_indices,
                  device=dev).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
model.load_state_dict(ck.get('model_state_dict', ck.get('model', ck))), 
model.eval()

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break
sch, ab = model.scheduler, model.scheduler.alphas_cumprod.to(dev)

# True latent std, measured on TEST inputs only via encode_sr of targets.
with torch.no_grad():
    TRUE_STD = float(np.mean([model.encode_sr(b['sr'].to(dev)).std().item()
                              for b in batches]))
print(f"\ntrue latent std = {TRUE_STD:.4f}")

def ddim(steps, renorm=None, eta=0.0, seed=0):
    """True DDIM.  renorm=None keeps x0 as-is; a float rescales x0's std to it."""
    outs = []
    for b in batches:
        torch.manual_seed(seed)
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        with torch.no_grad():
            z = torch.randn(B, model.num_patches, model.latent_dim, device=dev)
            cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
            sch.set_timesteps(steps)
            for t in sch.timesteps:
                ti = int(t); tt = t.repeat(B).to(dev).long()
                ct, cpool = model.stc(lr, cp, tt)
                eps = model.mtd(zt=z, t_steps=tt, cond_tokens=ct, cond_pooled=cpool)
                abt = ab[ti].clamp(min=1e-8)
                x0 = torch.nan_to_num((z - (1-abt).sqrt()*eps) / abt.sqrt())
                if renorm is not None:
                    s = x0.std(dim=(1,2), keepdim=True).clamp(min=1e-8)
                    x0 = x0 * (renorm / s)
                prev = ti - sch._step_ratio
                if prev < 0:
                    z = x0; break
                abp = ab[prev]
                if eta > 0:
                    sig = eta*((1-abp)/(1-abt)).sqrt()*(1-abt/abp).clamp(min=0).sqrt()
                    d = (1-abp-sig**2).clamp(min=0).sqrt()
                    z = abp.sqrt()*x0 + d*eps + sig*torch.randn_like(z)
                else:
                    z = abp.sqrt()*x0 + (1-abp).sqrt()*eps
            pred = model.decode_latent_to_sr(z.float(), lr.float())
        outs.append(compute_sr_metrics(pred.float(), sr.float()))
    return {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}

print(f"\n{'renorm':>10} {'steps':>6} {'eta':>4} {'PCC':>8} {'NMSE':>8} {'SNR dB':>8}")
print("-"*50)
for rn, lab in [(None,'off'), (TRUE_STD,'true_std')]:
    for steps in [5, 10, 20, 50, 100, 200]:
        m = ddim(steps, renorm=rn)
        print(f"{lab:>10} {steps:6d} {0.0:4.1f} {m['pcc']:8.4f} "
              f"{m['nmse']:8.4f} {m['snr']:8.2f}")
    print()
print("--- stochastic DDIM, best renorm ---")
for eta in [0.2, 0.5]:
    m = ddim(50, renorm=TRUE_STD, eta=eta)
    print(f"{'true_std':>10} {50:6d} {eta:4.1f} {m['pcc']:8.4f} "
          f"{m['nmse']:8.4f} {m['snr']:8.2f}")
print("-"*50)
print("reference: nearest 0.3560 | spline 0.8044 | 1-step 0.6561 "
      "| DDPM-posterior(shipped) 0.2023 | true-DDIM 0.5294")
