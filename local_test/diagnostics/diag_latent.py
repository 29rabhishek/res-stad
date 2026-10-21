"""Why is STAD not learning on a dataset?  Two quick measurements.

    python local_test/diagnostics/diag_latent.py --npz outputs/deap/deap_prc1.npz \
        --mae outputs/deap/mae/fold_0/best_model.pth
    (add --mae outputs/mae62/fold_0/best_model.pth --seed4 for the SEED-IV reference)

1. Latent scale.  The diffusion adds unit-variance noise to the MAE latent.
   If the latent's spread is far below 1, the signal is buried in the noise at
   almost every timestep and the denoiser cannot learn.
2. MAE round trip.  Decode(Encode(x)) per-channel PCC: the best any latent
   diffusion on this MAE can reach.
"""
import sys, argparse
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "res_stad"))
from train_fixed_montage import load_mae_from_kfold

p = argparse.ArgumentParser()
p.add_argument('--npz', default='')
p.add_argument('--mae', required=True)
p.add_argument('--seed4_dir', default='', help='SEED-IV processed dir instead of --npz')
p.add_argument('--n', type=int, default=256)
a = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

if a.npz:
    from dataset import npz_sr_data
    X = npz_sr_data.NPZSTADDataset(a.npz, 'val', max(npz_sr_data.load_meta(a.npz)['lr'])).sr_samples[:a.n]
else:
    from train_fixed_montage import SEED4STADDataset, create_split
    sp = create_split(a.seed4_dir, 5, 0)
    X = SEED4STADDataset(a.seed4_dir, sp['val'], hr_channels=62).sr_samples[:a.n]
x = torch.tensor(X, device=dev)
mae, cfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
mae.eval()
with torch.no_grad():
    lat, _, ids = mae.forward_encoder(x, mask_ratio=0.0)
    z = lat[:, 1:, :]
    print(f"\ninput   : std {x.std().item():.4f}")
    print(f"latent  : std {z.std().item():.4f}  mean {z.mean().item():.4f}  "
          f"abs-max {z.abs().max().item():.2f}")
    print(f"          (diffusion noise std is 1.0; SEED-IV's MAE measured 0.1527)")
    pred = mae.forward_decoder(lat, ids)
    rec = mae.unpatchify(pred)
    pc = rec - rec.mean(-1, keepdim=True); tc = x - x.mean(-1, keepdim=True)
    r = ((pc * tc).sum(-1) / torch.sqrt(pc.pow(2).sum(-1) * tc.pow(2).sum(-1) + 1e-12)).mean()
    print(f"round trip decode(encode(x)) per-channel PCC: {r.item():.4f}")
