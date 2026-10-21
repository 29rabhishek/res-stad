"""Pick the one-shot sampling settings on the VALIDATION subjects.

    python local_test/diagnostics/diag_tsweep.py --npz outputs/deap/deap_prc1.npz \
        --lr_channels 16 --mae outputs/deap/mae/fold_0/best_model.pth \
        --stad outputs/deap/stad_lr16/best_gen_stad_model.pth

One-shot sampling adds noise up to timestep t and predicts the clean latent in
one step.  t is a choice: too high and sqrt(alpha_bar) is near zero, so the
division amplifies the model's error; too low and the model barely has to do
anything.  t=900 was selected on SEED-IV and need not transfer to another
dataset, so sweep it here -- on validation, never on test.
"""
import sys, argparse
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "res_stad"))
from dataset import npz_sr_data
from train_fixed_montage import load_mae_from_kfold
from diffusion.stad_model import STADModel

p = argparse.ArgumentParser()
p.add_argument('--npz', required=True)
p.add_argument('--lr_channels', type=int, required=True)
p.add_argument('--mae', required=True)
p.add_argument('--stad', required=True)
p.add_argument('--split', default='val')
p.add_argument('--n', type=int, default=128)
p.add_argument('--batch', type=int, default=16)
p.add_argument('--ts', default='100,200,300,400,500,600,700,800,900,950')
p.add_argument('--k', type=int, default=4)
p.add_argument('--ddim_steps', type=int, default=0, help='also score N-step DDIM (0 = skip)')
a = p.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
meta = npz_sr_data.load_meta(a.npz)
ds = npz_sr_data.NPZSTADDataset(a.npz, a.split, a.lr_channels)
C = len(meta['names'])
is_miss = np.ones(C, bool); is_miss[ds.lr_indices] = False
miss_t = torch.tensor(is_miss, device=dev)
batches = []
seen = 0
for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False):
    batches.append(b); seen += len(b['lr'])
    if seen >= a.n: break

mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
model = STADModel(mae_encoder=mae, lr_channels=a.lr_channels, hr_channels=mcfg['in_chans'],
                  sr_channels=C, latent_dim=mcfg['embed_dim'], lr_channel_indices=ds.lr_indices,
                  device=dev, channel_positions=meta['positions'], seq_len=mcfg['time_len']).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
model.load_state_dict(ck.get('model_state_dict', ck), strict=False)
model.eval()
print(f"checkpoint epoch {ck.get('epoch')}, {seen} {a.split} windows, K={a.k}\n")


def score(fn):
    num = den = 0.0
    for b in batches:
        torch.manual_seed(0)
        sr = b['sr'].to(dev).float(); lr = b['lr'].to(dev).float()
        with torch.no_grad():
            pred = fn(b, lr).float()
        p_ = pred - pred.mean(-1, keepdim=True); t_ = sr - sr.mean(-1, keepdim=True)
        r = (p_ * t_).sum(-1) / torch.sqrt(p_.pow(2).sum(-1) * t_.pow(2).sum(-1) + 1e-12)
        m = (b['valid'].to(dev) & miss_t[None]).float()
        num += (r * m).sum().item(); den += m.sum().item()
    return num / max(den, 1)


# Does the output depend on the input electrodes at all?  Generate twice with
# the SAME noise seed but DIFFERENT observed channels (batch rolled by one).
# A conditioned model gives clearly different outputs; a model that has learned
# the unconditional mean gives nearly identical ones.
b0 = batches[0]
lr0 = b0['lr'].to(dev).float()
lr1 = torch.roll(lr0, 1, dims=0)
with torch.no_grad():
    torch.manual_seed(0)
    o0 = model.sample_sr_oneshot(lr0, t_start=900, n_samples=a.k).float()
    torch.manual_seed(0)
    o1 = model.sample_sr_oneshot(lr1, t_start=900, n_samples=a.k).float()
rel = ((o0 - o1).abs().mean() / o0.abs().mean()).item()
print(f"\ncondition sensitivity: swapping the observed channels changes the "
      f"output by {rel * 100:.1f}% of its own size")
print("  (>20% = the model uses the input; <5% = it ignores it and emits the "
      "unconditional mean)\n")

print(f"{'setting':>28} {'PCC_miss (val)':>15}")
print("-" * 45)
for t in [int(x) for x in a.ts.split(',')]:
    s = score(lambda b, lr, t=t: model.sample_sr_oneshot(
        lr, t_start=t, n_samples=a.k, bad_channel_mask=b['bad_mask'].to(dev)))
    print(f"{'one-shot t=' + str(t):>28} {s:15.4f}")
if a.ddim_steps:
    s = score(lambda b, lr: model.sample_sr(lr, num_inference_steps=a.ddim_steps,
                                            ddim=True, eta=0.0,
                                            bad_channel_mask=b['bad_mask'].to(dev)))
    print(f"{f'{a.ddim_steps}-step DDIM':>28} {s:15.4f}")
print("-" * 45)
print("Use the best t with --gen_val_t / the one-shot row; if every row is ~0 the "
      "model is not generating, whatever t is used.")
