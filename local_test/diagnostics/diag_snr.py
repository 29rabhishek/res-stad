"""Diagnose whether latent scale (std 0.15) explains the generative collapse.

Teacher-forced val PCC (0.7030) averages over t ~ U[0,1000).  Generation must
succeed at HIGH t.  This prints reconstruction quality per fixed t, plus a
partial-diffusion sweep, so we can see exactly where the model dies.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 compute_sr_metrics, load_mae_from_kfold)
from diffusion.stad_model import STADModel

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='outputs/preprocessed_data.npz')
p.add_argument('--mae', default='outputs/mae62/fold_0/best_model.pth')
p.add_argument('--stad', default='outputs/stad_fixed/best_stad_model.pth')
p.add_argument('--hr_channels', type=int, default=62)
p.add_argument('--n', type=int, default=256)
p.add_argument('--test_fold', type=int, default=0)
a = p.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
splits = create_split(a.data_path, n_folds=5, test_fold=a.test_fold)
ds = SEED4STADDataset(a.data_path, splits['test'], hr_channels=a.hr_channels)
print(f"test subjects {splits['test']}  windows {len(ds)}  using {a.n}")

mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
b0 = torch.utils.data.DataLoader(ds, batch_size=8)
hr0 = next(iter(b0))['hr'].to(dev)
with torch.no_grad():
    lat0, _, _ = mae.forward_encoder(hr0, mask_ratio=0.0)
n_patch = lat0.shape[1] - 1

model = STADModel(mae_encoder=mae, lr_channels=16, hr_channels=mcfg['in_chans'],
                  sr_channels=62, latent_dim=mcfg['embed_dim'], num_patches=n_patch,
                  lr_channel_indices=ds.lr_indices, device=dev).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
sd = ck.get('model_state_dict', ck.get('model', ck))
missing, unexp = model.load_state_dict(sd, strict=False)
missing = [k for k in missing if not k.startswith('mae_encoder.')]
print(f"loaded epoch {ck.get('epoch','?')}  missing(non-MAE) {len(missing)}  unexpected {len(unexp)}")
assert not missing, missing
model.eval()

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break

sch = model.scheduler
ab = sch.alphas_cumprod.to(dev)

def teacher_forced_at(t_fix):
    """forward() but with t pinned instead of random."""
    accs = []
    for b in batches:
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        with torch.no_grad():
            z0 = model.encode_sr(sr)
            ts = torch.full((B,), t_fix, device=dev, dtype=torch.long)
            cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
            ct, cpool = model.stc(lr, cp, ts)
            noise = torch.randn_like(z0)
            zt = sch.add_noise(z0, noise, ts)
            eps = model.mtd(zt=zt, t_steps=ts, cond_tokens=ct, cond_pooled=cpool)
            abt = ab[ts].view(B,1,1).clamp(1e-4,1.0)
            x0 = (zt - (1-abt).sqrt()*eps) / (abt.sqrt()+1e-8)
            x0 = torch.nan_to_num(x0).clamp(-10,10)
            pred = model.decode_latent_to_sr(x0.float(), lr.float())
        accs.append(compute_sr_metrics(pred.float(), sr.float())['pcc'])
    return float(np.mean(accs))

def generate_from(t_start, steps=50):
    """Reverse chain started from the TRUE latent noised to t_start.
    t_start=999 is ordinary generation (latent is ~pure noise there)."""
    accs = []
    sch.set_timesteps(steps)
    ts_all = [t for t in sch.timesteps if int(t) <= t_start]
    for b in batches:
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        with torch.no_grad():
            z0 = model.encode_sr(sr)
            tb = torch.full((B,), t_start, device=dev, dtype=torch.long)
            z = sch.add_noise(z0, torch.randn_like(z0), tb)
            cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
            for t in ts_all:
                tt = t.repeat(B).to(dev).long()
                ct, cpool = model.stc(lr, cp, tt)
                eps = model.mtd(zt=z, t_steps=tt, cond_tokens=ct, cond_pooled=cpool)
                z = sch.step(eps, t, z)
            pred = model.decode_latent_to_sr(z.float(), lr.float())
        accs.append(compute_sr_metrics(pred.float(), sr.float())['pcc'])
    return float(np.mean(accs))

print("\n--- latent scale ---")
with torch.no_grad():
    z = model.encode_sr(batches[0]['sr'].to(dev))
print(f"  encode_sr std = {z.std().item():.4f}  (diffusion assumes ~1.0)")

print("\n--- teacher-forced PCC at FIXED t (one algebraic step to x0) ---")
for t in [10, 50, 100, 200, 400, 700, 999]:
    snr = (z.std().item()**2)*ab[t].item()/(1-ab[t].item())
    print(f"  t={t:4d}  SNR={snr:8.4f}   PCC={teacher_forced_at(t):.4f}")

print("\n--- generation started from true latent noised to t_start ---")
for t in [100, 200, 400, 700, 999]:
    print(f"  t_start={t:4d}   PCC={generate_from(t):.4f}")
print("\n(t_start=999 == ordinary sample_sr; low t_start isolates the denoiser)")
