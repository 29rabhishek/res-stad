"""ONE benchmark, ONE metric definition, ONE set of windows.

Motivation: the project currently has baseline numbers from three different
scripts using two metric definitions and two 'nearest electrode' definitions
(spatial nearest scored 0.3560, index nearest 0.6695 -- physically impossible
for spatial to be worse if the montage is right).  Nothing publishable can be
built on that.  This computes every method on identical windows and reports
BOTH metric forms side by side.

Self-contained: channel names and the SEED->MNE mapping are inlined so the
eegsr package is not required on the server.
"""
import sys, argparse, numpy as np, torch
sys.path.insert(0, 'res_stad')
from train_fixed_montage import (SEED4STADDataset, create_split,
                                 compute_sr_metrics, load_mae_from_kfold,
                                 get_seed4_channel_indices)
from diffusion.stad_model import STADModel

SEED_IV_CHANNELS = (
    "FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ",
    "F2","F4","F6","F8","FT7","FC5","FC3","FC1","FCZ","FC2",
    "FC4","FC6","FT8","T7","C5","C3","C1","CZ","C2","C4",
    "C6","T8","TP7","CP5","CP3","CP1","CPZ","CP2","CP4","CP6",
    "TP8","P7","P5","P3","P1","PZ","P2","P4","P6","P8",
    "PO7","PO5","PO3","POZ","PO4","PO6","PO8","CB1","O1","OZ",
    "O2","CB2")
_ALIAS = {"CB1": "I1", "CB2": "I2"}
_FIX = {"Fp1":"Fp1","Fpz":"Fpz","Fp2":"Fp2","Af3":"AF3","Af4":"AF4",
    "Ft7":"FT7","Fc5":"FC5","Fc3":"FC3","Fc1":"FC1","Fcz":"FCz","Fc2":"FC2",
    "Fc4":"FC4","Fc6":"FC6","Ft8":"FT8","Tp7":"TP7","Cp5":"CP5","Cp3":"CP3",
    "Cp1":"CP1","Cpz":"CPz","Cp2":"CP2","Cp4":"CP4","Cp6":"CP6","Tp8":"TP8",
    "Po7":"PO7","Po5":"PO5","Po3":"PO3","Poz":"POz","Po4":"PO4","Po6":"PO6",
    "Po8":"PO8","I1":"I1","I2":"I2","Oz":"Oz"}

def mne_names():
    out = []
    for ch in SEED_IV_CHANNELS:
        c = _ALIAS.get(ch.upper(), ch)
        c = c[0].upper() + c[1:].lower() if len(c) > 1 else c.upper()
        out.append(_FIX.get(c, c))
    return out

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='outputs/eeg_processed_data')
p.add_argument('--mae',  default='outputs/mae62/fold_0/best_model.pth')
p.add_argument('--stad', default='outputs/stad_fixed/best_stad_model.pth')
p.add_argument('--hr_channels', type=int, default=62)
p.add_argument('--lr_channels', type=int, default=16, help='31 / 16 / 8 = x2 / x4 / x8')
p.add_argument('--n', type=int, default=256)
p.add_argument('--split', default='test', choices=['val','test'])
p.add_argument('--test_fold', type=int, default=0)
p.add_argument('--residual_base', choices=['none','idw'], default='none',
               help="use 'idw' for a checkpoint trained with --residual_base idw: "
                    "the model outputs a CORRECTION to IDW, so IDW must be added "
                    "back. Without this the bare residual is scored against the "
                    "full signal and PCC collapses to ~0.")
p.add_argument('--latent_scale', type=float, default=1.0,
               help='fallback only: a checkpoint that stores its own latent_scale '
                    'overrides this on load')
a = p.parse_args()

def perchan(pred, targ, idx=None, eps=1e-8):
    if idx is not None:
        pred, targ = pred[:, idx], targ[:, idx]
    p_ = pred - pred.mean(dim=-1, keepdim=True)
    t_ = targ - targ.mean(dim=-1, keepdim=True)
    num = (p_ * t_).sum(dim=-1)
    den = torch.sqrt((p_.pow(2).sum(-1)+eps)*(t_.pow(2).sum(-1)+eps))
    return (num/den).mean().item()

def score(pred, targ):
    m = compute_sr_metrics(pred.float(), targ.float())
    # PCC_miss: unobserved channels only, the strict form; PCC_chan covers all
    # 62, which is what a full-montage reconstruction metric implies.
    return (m['pcc'], perchan(pred.float(), targ.float()),
            perchan(pred.float(), targ.float(), MISS), m['nmse'], m['snr'])

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
splits = create_split(a.data_path, n_folds=5, test_fold=a.test_fold)
ds = SEED4STADDataset(a.data_path, splits[a.split], lr_channels=a.lr_channels,
                      hr_channels=a.hr_channels)
mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
hr0 = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))['hr'].to(dev)
with torch.no_grad():
    l0, _, _ = mae.forward_encoder(hr0, mask_ratio=0.0)
model = STADModel(mae_encoder=mae, lr_channels=a.lr_channels, hr_channels=mcfg['in_chans'],
                  sr_channels=62, latent_dim=mcfg['embed_dim'],
                  num_patches=l0.shape[1]-1, lr_channel_indices=ds.lr_indices,
                  device=dev, latent_scale=a.latent_scale).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
miss, _ = model.load_state_dict(
    ck.get('model_state_dict', ck.get('model', ck)), strict=False)
assert not [k for k in miss if not k.startswith('mae_encoder.')], miss
print(f"loaded {a.stad} (latent_scale {float(model.latent_scale):.4f})")
model.eval()

dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n: break
lr_idx = np.asarray(get_seed4_channel_indices(a.lr_channels), dtype=int)
MISS = torch.tensor([i for i in range(62) if i not in set(lr_idx.tolist())], device=dev)
print(f"split={a.split} subjects {splits[a.split]} n={seen}")

# electrode positions
import mne
mne.set_log_level('ERROR')
names = mne_names()
chpos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
low = {k.lower(): v for k, v in chpos.items()}
missing = [n for n in names if n.lower() not in low]
assert not missing, f"unplaced channels: {missing}"
pos = np.stack([low[n.lower()] for n in names])
pos = pos / np.abs(pos).max()
print(f"montage OK: all 62 channels placed")

d = np.linalg.norm(pos[:, None, :] - pos[lr_idx][None, :, :], axis=-1)
nn_spatial = d.argmin(axis=1)
nn_index = np.abs(np.arange(62)[:, None] - lr_idx[None, :]).argmin(axis=1)
print(f"spatial vs index nearest agree on {int((nn_spatial==nn_index).sum())}/62 channels")

rows = []
def add(label, fn):
    acc = [[], [], [], [], []]
    for b in batches:
        torch.manual_seed(0)
        sr = b['sr'].to(dev)
        pred = fn(b, sr)
        for i, v in enumerate(score(pred, sr)): acc[i].append(v)
    rows.append((label, *[float(np.mean(x)) for x in acc]))

add("nearest electrode (3-D position)", lambda b, sr: sr[:, lr_idx, :][:, nn_spatial, :])
add("nearest electrode (channel index)", lambda b, sr: sr[:, lr_idx, :][:, nn_index, :])

# IDW over the 4 nearest observed electrodes
k = 4
order = np.argsort(d, axis=1)[:, :k]
w = 1.0 / np.maximum(np.take_along_axis(d, order, axis=1), 1e-6)
w = w / w.sum(axis=1, keepdims=True)
wt = torch.tensor(w, device=dev, dtype=torch.float32)
ot = torch.tensor(order, device=dev, dtype=torch.long)
add("IDW (k=4)",
    lambda b, sr: (sr[:, lr_idx, :][:, ot.reshape(-1), :]
                   .reshape(sr.shape[0], 62, k, -1) * wt[None,:,:,None]).sum(2))

def _idw(sr):
    return (sr[:, lr_idx, :][:, ot.reshape(-1), :]
            .reshape(sr.shape[0], 62, k, -1) * wt[None,:,:,None]).sum(2)

_lab = ("diffusion one-shot (t=900,K=8)" if a.residual_base == 'none'
        else "diffusion residual + IDW (t=900,K=8)")
add(_lab, lambda b, sr: model.sample_sr_oneshot(
        b['lr'].to(dev), t_start=900, n_samples=8,
        base=_idw(sr) if a.residual_base == 'idw' else None))

# The PAPER describes the standard multi-step reverse diffusion process, not
# single-step x0 prediction.  This row is the paper's method as written, and
# it is the number the paper must report.  (sample_sr now defaults to true
# DDIM; the shipped ancestral-DDPM default scored 0.2023.)
add("diffusion 50-step DDIM (paper's method)",
    lambda b, sr: model.sample_sr(b['lr'].to(dev), num_inference_steps=50,
                                  ddim=True, eta=0.0))

def spline(b, sr):
    lrnp = sr[:, lr_idx, :].cpu().numpy()
    info = mne.create_info(names, 200.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"),
                     on_missing="warn", verbose=False)
    bad = [names[i] for i in range(62) if i not in set(lr_idx.tolist())]
    out = np.zeros((len(lrnp), 62, lrnp.shape[-1]))
    for i, win in enumerate(lrnp):
        full = np.zeros((62, win.shape[-1])); full[lr_idx] = win
        raw = mne.io.RawArray(full, info, verbose=False); raw.info["bads"] = bad
        raw.interpolate_bads(mode="accurate", verbose=False)
        out[i] = raw.get_data()
    return torch.tensor(out, device=dev, dtype=sr.dtype)
add("spherical spline", spline)

hdr = f"{'method':>38} {'PCC_miss':>9} {'PCC_all':>8} {'PCC_glob':>9} {'NMSE':>8} {'SNR':>7}"
print("\n" + hdr); print("-"*len(hdr))
for r in sorted(rows, key=lambda x: -x[3]):
    print(f"{r[0]:>38} {r[3]:9.4f} {r[2]:8.4f} {r[1]:9.4f} {r[4]:8.4f} {r[5]:7.2f}")
print("-"*len(hdr))
print("PCC_miss = unobserved channels only (strict); PCC_all = all 62 channels "
      "(what a full-montage metric implies); sorted by PCC_miss")
