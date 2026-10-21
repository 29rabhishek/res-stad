"""How much can the denoiser's conditioning possibly tell it? (Finding A)

    python local_test/diagnostics/diag_cond_ceiling.py --npz outputs/deap_raw/deap_raw_prc1.npz \
        --mae outputs/deap_raw/mae/fold_0/best_model.pth \
        --stad outputs/deap_raw/stad_lr16/best_gen_stad_model.pth --lr_channels 16

The original Stage 0 plan asked for an "oracle conditioning" run: feed the full
62-channel ground truth to the STC and see whether generation still fails.  That
cannot be run on a trained checkpoint -- the STC's conv, positional embedding
and graph harmonics are all sized for the observed channel count, so a
62-channel input does not fit a 16-channel module.  This answers the same
question a stronger way, by bounding what ANY denoiser could extract from the
conditioning the STC produces.

The STC ends with

    cond = norm(transformer(features)).reshape(B, C, n_patches, D).mean(dim=2)

so the denoiser receives C vectors with the time axis averaged away.  We take
the tensor on both sides of that mean and ask, for each latent patch n, how well
an OPTIMAL LINEAR READOUT predicts the true latent z0[:, n, :]:

  pooled    features = cond            (B, C*D)  -- identical for every patch,
            which is exactly what the cross-attention sees today.  A separate
            regressor is fitted per patch, so the patch index is still available:
            this is the most generous possible reading of the current design.
  per-patch features = pre_pool[:,:,n,:] (B, C*D) -- the same information with
            the time axis kept, i.e. what the Stage 1 change would expose.

Both are fitted on one half of the windows, the ridge strength is chosen on a
quarter, and the number reported is from the remaining quarter.  Predicted
latents are decoded through the model's own decoder and scored as PCC_miss, so
the three rows are directly comparable to the benchmark tables.

A third row, decode(encode(truth)), is the architecture's ceiling: no diffusion
can beat it, whatever the conditioning.
"""
import sys
import argparse
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "res_stad"))
from train_fixed_montage import (
    SEED4STADDataset, create_split, load_mae_from_kfold, get_seed4_channel_indices
)
from diffusion.stad_model import STADModel

p = argparse.ArgumentParser()
p.add_argument('--data_path', default='', help='SEED-IV processed dir')
p.add_argument('--npz', default='', help='prepared NPZ (DEAP / Localize-MI)')
p.add_argument('--mae', required=True)
p.add_argument('--stad', required=True)
p.add_argument('--lr_channels', type=int, default=16)
p.add_argument('--hr_channels', type=int, default=31, help='SEED-IV dataset only')
p.add_argument('--n', type=int, default=256, help='windows: half to fit, a quarter to pick lambda, a quarter to report')
p.add_argument('--batch', type=int, default=16)
p.add_argument('--split', default='test', choices=['val', 'test'])
p.add_argument('--test_fold', type=int, default=0)
p.add_argument('--cond_t', type=int, default=900,
               help='timestep the conditioning is computed at; the STC is a '
                    'function of t, and generation spends most of its steps high')
a = p.parse_args()
if not (a.data_path or a.npz):
    raise SystemExit("pass --data_path (SEED-IV) or --npz")

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---- data ------------------------------------------------------------------
if a.npz:
    from dataset import npz_sr_data
    ds = npz_sr_data.NPZSTADDataset(a.npz, a.split, a.lr_channels)
    lr_idx = np.asarray(ds.lr_indices, dtype=int)
    n_sr, positions = ds.sr_samples.shape[1], ds.positions
else:
    splits = create_split(a.data_path, n_folds=5, test_fold=a.test_fold)
    ds = SEED4STADDataset(a.data_path, splits[a.split],
                          lr_channels=a.lr_channels, hr_channels=a.hr_channels)
    lr_idx = np.asarray(get_seed4_channel_indices(a.lr_channels), dtype=int)
    n_sr, positions = 62, None

batches, seen = [], 0
for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False):
    batches.append(b); seen += b['lr'].shape[0]
    if seen >= a.n:
        break
print(f"{seen} windows, {n_sr} channels, {a.lr_channels} observed")

# ---- model -----------------------------------------------------------------
mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
mae.eval()
model = STADModel(
    mae_encoder=mae, lr_channels=a.lr_channels, hr_channels=mcfg['in_chans'],
    sr_channels=n_sr, latent_dim=mcfg['embed_dim'],
    lr_channel_indices=lr_idx, device=dev, channel_positions=positions,
    seq_len=mcfg['time_len'],
).to(dev)
ck = torch.load(a.stad, map_location=dev, weights_only=False)
missing, _ = model.load_state_dict(ck.get('model_state_dict', ck.get('model', ck)),
                                   strict=False)
assert not [k for k in missing if not k.startswith('mae_encoder.')], missing
model.eval()
print(f"loaded {a.stad} (latent_scale {float(model.latent_scale):.4f})")

C, N, D = a.lr_channels, model.num_patches, model.latent_dim
miss = np.array([i for i in range(n_sr) if i not in set(lr_idx.tolist())])

# The STC's last op before the reshape+mean is self.norm, so its OUTPUT is the
# unpooled (B, C*n_patches, D) tensor.  A hook reads it without duplicating the
# forward pass, so there is no risk of the copy drifting from the real one.
_grab = {}
model.stc.norm.register_forward_hook(lambda m, i, o: _grab.__setitem__('pre', o))

PRE, Z0, SR, VALID = [], [], [], []
with torch.no_grad():
    for b in batches:
        lr = b['lr'].to(dev).float()
        sr = b['sr'].to(dev).float()
        B = lr.shape[0]
        t = torch.full((B,), a.cond_t, device=dev, dtype=torch.long)
        pos = model.lr_positions.unsqueeze(0).expand(B, -1, -1).to(dev)
        bad = b['bad_mask'].to(dev) if 'bad_mask' in b else None
        model.stc(lr, pos, t, bad_mask=None if bad is None else bad.float())
        PRE.append(_grab['pre'].reshape(B, C, N, D).float().cpu())
        Z0.append(model.encode_sr(sr).float().cpu())
        SR.append(sr.cpu())
        VALID.append(b['valid'].cpu() if 'valid' in b else torch.ones(B, n_sr, dtype=torch.bool))
PRE = torch.cat(PRE); Z0 = torch.cat(Z0); SR = torch.cat(SR); VALID = torch.cat(VALID)
n = len(Z0)
print(f"conditioning captured: pre-pool {tuple(PRE.shape)}, latent {tuple(Z0.shape)}")

# ---- how much of the latent even varies along time? ------------------------
zc = Z0.mean(dim=1, keepdim=True)                    # patch-constant component
var_const = zc.expand_as(Z0).var().item()
var_total = Z0.var().item()
print(f"\nlatent variance: {100 * var_const / var_total:5.1f}% is patch-CONSTANT, "
      f"{100 * (1 - var_const / var_total):5.1f}% varies along time")
print("  (a time-averaged conditioning can only ever address the first part)")

# ---- splits ----------------------------------------------------------------
rng = np.random.default_rng(0)
perm = rng.permutation(n)
n_fit, n_pick = n // 2, n // 4
i_fit, i_pick, i_rep = perm[:n_fit], perm[n_fit:n_fit + n_pick], perm[n_fit + n_pick:]
print(f"fit {len(i_fit)} / choose lambda {len(i_pick)} / report {len(i_rep)} windows")
LAMBDAS = [1e-2, 1e-1, 1.0, 10.0, 100.0]


def ridge_predict(X, Y, lam):
    """Dual ridge: n << d, so solve the (n x n) Gram system.

    X: (n, d) centred features, Y: (n, k) centred targets.
    Returns a closure mapping new centred features to predictions.
    """
    K = X @ X.T
    A = torch.linalg.solve(K + lam * torch.eye(len(K), dtype=K.dtype), Y)
    return lambda Xn: (Xn @ X.T) @ A


def latent_ceiling(features_for_patch):
    """Per-patch ridge from conditioning to the true latent; returns (n_rep, N, D)."""
    out = torch.zeros(len(i_rep), N, D)
    for nn in range(N):
        X = features_for_patch(nn).double()
        Y = Z0[:, nn, :].double()
        xm, ym = X[i_fit].mean(0, keepdim=True), Y[i_fit].mean(0, keepdim=True)
        Xf, Yf = X[i_fit] - xm, Y[i_fit] - ym
        best = None
        for lam in LAMBDAS:
            f = ridge_predict(Xf, Yf, lam)
            err = (f(X[i_pick] - xm) + ym - Y[i_pick]).pow(2).mean().item()
            if best is None or err < best[0]:
                best = (err, lam)
        f = ridge_predict(Xf, Yf, best[1])
        out[:, nn, :] = (f(X[i_rep] - xm) + ym).float()
    return out


def decode(lat):
    """Latent -> signal, in the model's own decoder, batched."""
    outs = []
    with torch.no_grad():
        for s in range(0, len(lat), a.batch):
            z = lat[s:s + a.batch].to(dev)
            outs.append(model.decode_latent_to_sr(z, None).float().cpu())
    return torch.cat(outs)


def pcc_miss(pred, targ, valid, eps=1e-8):
    p_ = pred - pred.mean(-1, keepdim=True)
    t_ = targ - targ.mean(-1, keepdim=True)
    r = (p_ * t_).sum(-1) / torch.sqrt((p_.pow(2).sum(-1) + eps) * (t_.pow(2).sum(-1) + eps))
    m = torch.zeros(targ.shape[1], dtype=torch.bool); m[miss] = True
    m = m[None] & valid
    return float((r * m).sum() / m.sum().clamp(min=1))


rep_sr, rep_valid = SR[i_rep], VALID[i_rep]
rows = []

# 1. architecture ceiling: the true latent, decoded. Nothing can beat this.
rows.append(("decode(encode(truth)) -- architecture ceiling",
             pcc_miss(decode(Z0[i_rep]), rep_sr, rep_valid)))

# 2. what the denoiser receives today: time-averaged conditioning
cond = PRE.mean(dim=2).reshape(n, C * D)             # (n, C*D), same for all patches
rows.append(("best linear readout of the POOLED conditioning (today)",
             pcc_miss(decode(latent_ceiling(lambda nn: cond)), rep_sr, rep_valid)))

# 3. the same information with the time axis kept
rows.append(("best linear readout of the PER-PATCH conditioning (Stage 1)",
             pcc_miss(decode(latent_ceiling(lambda nn: PRE[:, :, nn, :].reshape(n, C * D))),
                      rep_sr, rep_valid)))

w = max(len(r[0]) for r in rows)
print(f"\n{'':<{w}} {'PCC_miss':>9}")
print("-" * (w + 10))
for name, v in rows:
    print(f"{name:<{w}} {v:9.4f}")
print("-" * (w + 10))
print("held-out windows, unobserved channels only, recorded channels only.")
print("Row 2 bounds what ANY denoiser can do with the conditioning as it is "
      "built today.\nIf row 2 is near zero while row 3 is not, the time-average "
      "is the bottleneck and\nthe Stage 1 change is worth making. If rows 2 and "
      "3 are both near zero, the\nconditioning itself is uninformative and the "
      "STC change will not help.")
