"""Sweep eta and step count for the reverse chain. No retraining involved.

sample_sr() uses eta=1.0 (ancestral DDPM) by omission.  With a low-variance
latent this re-noises x0 at every step.  eta=0.0 is deterministic DDIM.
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
sd = ck.get('model_state_dict', ck.get('model', ck))
miss, _ = model.load_state_dict(sd, strict=False)
assert not [k for k in miss if not k.startswith('mae_encoder.')]
model.eval()
print(f"loaded epoch {ck.get('epoch','?')}   test subjects {splits['test']}")

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break
sch, ab = model.scheduler, model.scheduler.alphas_cumprod.to(dev)

def run(eta, steps, seed=0):
    """Exactly sample_sr(), but with eta and step count controllable."""
    out = []
    for b in batches:
        torch.manual_seed(seed)
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        with torch.no_grad():
            z = torch.randn(B, model.num_patches, model.latent_dim, device=dev)
            cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
            sch.set_timesteps(steps)
            for t in sch.timesteps:
                tt = t.repeat(B).to(dev).long()
                ct, cpool = model.stc(lr, cp, tt)
                eps = model.mtd(zt=z, t_steps=tt, cond_tokens=ct, cond_pooled=cpool)
                z = sch.step(eps, t, z, eta=eta)
            pred = model.decode_latent_to_sr(z.float(), lr.float())
        out.append(compute_sr_metrics(pred.float(), sr.float()))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}

def one_shot(t_fix=999):
    """Single x0 prediction from pure noise -- the no-iteration ceiling."""
    out = []
    for b in batches:
        torch.manual_seed(0)
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        B = lr.shape[0]
        with torch.no_grad():
            z = torch.randn(B, model.num_patches, model.latent_dim, device=dev)
            tt = torch.full((B,), t_fix, device=dev, dtype=torch.long)
            cp = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
            ct, cpool = model.stc(lr, cp, tt)
            eps = model.mtd(zt=z, t_steps=tt, cond_tokens=ct, cond_pooled=cpool)
            abt = ab[tt].view(B,1,1).clamp(1e-4,1.0)
            x0 = ((z - (1-abt).sqrt()*eps)/(abt.sqrt()+1e-8)).nan_to_num().clamp(-10,10)
            pred = model.decode_latent_to_sr(x0.float(), lr.float())
        out.append(compute_sr_metrics(pred.float(), sr.float()))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}

print(f"\n{'eta':>5} {'steps':>6} {'PCC':>8} {'NMSE':>8} {'SNR dB':>8}")
print("-"*40)
for eta in [0.0, 0.2, 0.5, 1.0]:
    for steps in [50, 200]:
        m = run(eta, steps)
        print(f"{eta:5.1f} {steps:6d} {m['pcc']:8.4f} {m['nmse']:8.4f} {m['snr']:8.2f}")
m = one_shot()
print("-"*40)
print(f"{'1-step x0 from t=999':>20}  {m['pcc']:8.4f} {m['nmse']:8.4f} {m['snr']:8.2f}")
print("\nreference:  nearest 0.3560 | spline 0.8044 | current sample_sr 0.2023")
