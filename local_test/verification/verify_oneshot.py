"""Confirm the PATCHED model methods reproduce the diagnostic numbers.

Calls model.sample_sr_oneshot() and model.sample_sr() directly -- the real
code paths -- rather than reimplementing the loop.  Expected on test
(subjects 7/10/15), epoch 80:
    sample_sr_oneshot(t_start=900, n_samples=8)  ~ PCC 0.7181  NMSE 0.4683
    sample_sr(ddim=True, 50 steps)               ~ PCC 0.5294  NMSE 0.7083
    sample_sr(ddim=False, eta=1.0)  [old bug]    ~ PCC 0.2023  NMSE 1.1996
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
p.add_argument('--split', default='test', choices=['val','test'])
p.add_argument('--test_fold', type=int, default=0)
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
print(f"epoch {ck.get('epoch','?')}  split={a.split}  subjects {splits[a.split]}")

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break

def run(fn, label, expect):
    outs = []
    for b in batches:
        torch.manual_seed(0)
        lr, sr = b['lr'].to(dev), b['sr'].to(dev)
        with torch.no_grad():
            pred = fn(lr)
        outs.append(compute_sr_metrics(pred.float(), sr.float()))
    m = {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}
    ok = "OK " if abs(m['pcc'] - expect) < 0.04 else "DIFF"
    print(f"  [{ok}] {label:34s} PCC {m['pcc']:.4f} NMSE {m['nmse']:.4f} "
          f"SNR {m['snr']:6.2f}   (expected ~{expect:.4f})")
    return m

print("\n--- patched model methods, called directly ---")
run(lambda lr: model.sample_sr_oneshot(lr, t_start=900, n_samples=8),
    "sample_sr_oneshot(900, K=8)", 0.7181)
run(lambda lr: model.sample_sr(lr, num_inference_steps=50, ddim=True, eta=0.0),
    "sample_sr(ddim=True, 50)", 0.5294)
run(lambda lr: model.sample_sr(lr, num_inference_steps=50, ddim=False, eta=1.0),
    "sample_sr(old buggy default)", 0.2023)
print("\nIf all three read OK, the patched code matches the diagnostics.")
