"""x0-magnitude control in the reverse chain.  No retraining.

Findings so far: latent std ~0.15, but clip_x0=10 is 66 sigma (never fires),
and cosine's near-zero terminal SNR amplifies x0 by 34x at the first step.
This (a) traces x0 std through the chain and (b) sweeps a scale-appropriate
clip, plus TRUE DDIM (step() calls its eta=0 branch DDIM but actually returns
the DDPM posterior mean, which is a different, variance-collapsing chain).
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
model.load_state_dict(ck.get('model_state_dict', ck.get('model', ck)), strict=False)
model.eval()

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break
sch, ab = model.scheduler, model.scheduler.alphas_cumprod.to(dev)

TRUE_STD = None
with torch.no_grad():
    TRUE_STD = model.encode_sr(batches[0]['sr'].to(dev)).std().item()
print(f"\ntrue latent std = {TRUE_STD:.4f}   clip_x0 currently = {sch.clip_x0}"
      f"  ({sch.clip_x0/TRUE_STD:.0f} sigma)")

def chain(eta, steps, clip, ddim=False, trace=False, seed=0):
    outs = []
    for bi, b in enumerate(batches):
        torch.manual_seed(seed)
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        with torch.no_grad():
            z = torch.randn(B, model.num_patches, model.latent_dim, device=dev)
            cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
            sch.set_timesteps(steps)
            ts = list(sch.timesteps)
            for i, t in enumerate(ts):
                ti = int(t)
                tt = t.repeat(B).to(dev).long()
                ct, cpool = model.stc(lr, cp, tt)
                eps = model.mtd(zt=z, t_steps=tt, cond_tokens=ct, cond_pooled=cpool)
                abt = ab[ti].clamp(min=1e-8)
                x0 = (z - (1-abt).sqrt()*eps) / abt.sqrt()
                x0 = torch.nan_to_num(x0)
                raw = x0.std().item()
                if clip is not None:
                    x0 = x0.clamp(-clip, clip)
                if trace and bi == 0 and (i < 4 or i % 12 == 0 or i == len(ts)-1):
                    print(f"    t={ti:4d}  x0_std raw {raw:9.3f} -> clipped "
                          f"{x0.std().item():7.4f}   z_std {z.std().item():7.4f}")
                prev = ti - sch._step_ratio
                if prev < 0:
                    z = x0; break
                abp = ab[prev]
                if ddim:                       # true DDIM
                    z = abp.sqrt()*x0 + (1-abp).sqrt()*eps
                else:                          # DDPM posterior
                    ca = abt/abp; cb = 1-ca; bp = 1-abt
                    z = (abp.sqrt()*cb/bp)*x0 + (ca.sqrt()*(1-abp)/bp)*z
                    if eta > 0:
                        v = ((1-abp)/bp*cb).clamp(min=0)*(eta**2)
                        z = z + v.sqrt()*torch.randn_like(z)
            pred = model.decode_latent_to_sr(z.float(), lr.float())
        outs.append(compute_sr_metrics(pred.float(), sr.float()))
    return {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}

print("\n--- x0 magnitude through the chain (current settings, eta=1, clip=10) ---")
chain(1.0, 50, 10.0, trace=True)

print(f"\n{'mode':>12} {'eta':>4} {'clip':>6} {'PCC':>8} {'NMSE':>8} {'SNR dB':>8}")
print("-"*52)
for ddim, eta in [(False,1.0), (False,0.0), (True,0.0)]:
    for clip in [10.0, 1.0, 3*TRUE_STD, 2*TRUE_STD]:
        m = chain(eta, 50, clip, ddim=ddim)
        name = "DDIM" if ddim else "DDPM"
        print(f"{name:>12} {eta:4.1f} {clip:6.2f} {m['pcc']:8.4f} "
              f"{m['nmse']:8.4f} {m['snr']:8.2f}")
print("-"*52)
print("reference: nearest 0.3560 | spline 0.8044 | 1-step x0 0.6561 | current 0.2023")
