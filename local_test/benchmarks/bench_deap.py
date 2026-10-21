"""Interpolation baselines on DEAP at 2x -- no GPU, no model, no training.

Purpose: SEED-IV showed IDW (0.8385 per-channel PCC) beating a trained
diffusion model (0.6309) at 4x (16->62).  The open question is whether that is
general or specific to 4x.  DEAP is 32 channels, so 16->32 is 2x -- the same
ratio SRGDiff reports 0.9113 at.

If interpolation is similarly dominant here, the finding generalises across
upsampling ratios.  If interpolation is markedly WEAKER at 2x, that supports
the volume-conduction account (electrodes ~3cm apart retain spatial detail
that ~6cm spacing has already lost) and the honest claim becomes
"viable at 2x, not at 4x".

Runs on CPU alongside a training job.
"""
import argparse, glob, os, numpy as np, torch

# DEAP's 32-channel Geneva order, fixed by the dataset -- do not sort.
DEAP_CHANNELS = ("Fp1","AF3","F3","F7","FC5","FC1","C3","T7","CP5","CP1","P3",
    "P7","PO3","O1","Oz","Pz","Fp2","AF4","Fz","F4","F8","FC6","FC2","Cz","C4",
    "T8","CP6","CP2","P4","P8","PO4","O2")

p = argparse.ArgumentParser()
p.add_argument('--root', default='/DATA/EEG-MTP/DEAP-PrC_final')
p.add_argument('--subjects', default='s28,s29,s30,s31,s32',
               help='held-out subjects (comma separated)')
p.add_argument('--n', type=int, default=512, help='windows to score')
p.add_argument('--fs', type=float, default=128.0)
p.add_argument('--k', type=int, default=4)
p.add_argument('--skip_spline', action='store_true')
a = p.parse_args()

def perchan(pred, targ, eps=1e-8):
    pc = pred - pred.mean(-1, keepdims=True)
    tc = targ - targ.mean(-1, keepdims=True)
    num = (pc*tc).sum(-1)
    den = np.sqrt((pc**2).sum(-1)+eps) * np.sqrt((tc**2).sum(-1)+eps)
    return float((num/den).mean())

def glob_pcc(pred, targ, eps=1e-8):
    p_ = pred.reshape(len(pred), -1); t_ = targ.reshape(len(targ), -1)
    p_ = p_ - p_.mean(1, keepdims=True); t_ = t_ - t_.mean(1, keepdims=True)
    num = (p_*t_).sum(1)
    den = np.sqrt((p_**2).sum(1)+eps) * np.sqrt((t_**2).sum(1)+eps)
    return float((num/den).mean())

def nmse_snr(pred, targ, eps=1e-8):
    p_ = pred.reshape(len(pred), -1); t_ = targ.reshape(len(targ), -1)
    mse = ((p_-t_)**2).mean(1); sp = (t_**2).mean(1)
    return float((mse/(sp+eps)).mean()), float((10*np.log10((sp+eps)/(mse+eps))).mean())

# load held-out subjects
subs = [s.strip() for s in a.subjects.split(',')]
chunks = []
for s in subs:
    f = os.path.join(a.root, s, 'X_prc1.npy')
    if not os.path.exists(f):
        print(f"  missing {f}, skipping"); continue
    chunks.append(np.load(f))
assert chunks, "no subject files loaded"
X = np.concatenate(chunks)[:a.n].astype(np.float64)
print(f"subjects {subs}  ->  {X.shape}  (windows, channels, samples)")

C = X.shape[1]
assert C == 32, f"expected 32 DEAP channels, got {C}"
lr_idx = np.arange(0, 32, 2)          # 16 of 32 = 2x decimation
print(f"LR channels ({len(lr_idx)}): {[DEAP_CHANNELS[i] for i in lr_idx]}")

import mne; mne.set_log_level('ERROR')
mont = mne.channels.make_standard_montage("standard_1005")
ch_pos = mont.get_positions()["ch_pos"]
low = {k.lower(): v for k, v in ch_pos.items()}
missing = [c for c in DEAP_CHANNELS if c.lower() not in low]
assert not missing, f"unplaced: {missing}"
pos = np.stack([low[c.lower()] for c in DEAP_CHANNELS]); pos = pos/np.abs(pos).max()
print("montage OK: all 32 channels placed")

d = np.linalg.norm(pos[:, None, :] - pos[lr_idx][None, :, :], axis=-1)
lr = X[:, lr_idx, :]
rows = []

nn = d.argmin(axis=1)
rows.append(("nearest electrode (3-D)", lr[:, nn, :]))

order = np.argsort(d, axis=1)[:, :a.k]
w = 1.0/np.maximum(np.take_along_axis(d, order, axis=1), 1e-6)
w = w/w.sum(1, keepdims=True)
rows.append((f"IDW (k={a.k})", (lr[:, order.reshape(-1), :]
             .reshape(len(lr), 32, a.k, -1) * w[None,:,:,None]).sum(2)))

if not a.skip_spline:
    info = mne.create_info(list(DEAP_CHANNELS), a.fs, "eeg")
    info.set_montage(mont, on_missing="warn", verbose=False)
    bad = [DEAP_CHANNELS[i] for i in range(32) if i not in set(lr_idx.tolist())]
    out = np.zeros_like(X)
    for i in range(len(X)):
        full = np.zeros((32, X.shape[-1])); full[lr_idx] = lr[i]
        raw = mne.io.RawArray(full, info, verbose=False); raw.info["bads"] = bad
        raw.interpolate_bads(mode="accurate", verbose=False)
        out[i] = raw.get_data()
    rows.append(("spherical spline", out))

print(f"\n{'method':>28} {'PCC_glob':>9} {'PCC_chan':>9} {'NMSE':>8} {'SNR':>7}")
print("-"*66)
for name, pred in sorted(rows, key=lambda r: -perchan(r[1], X)):
    nm, sn = nmse_snr(pred, X)
    print(f"{name:>28} {glob_pcc(pred,X):9.4f} {perchan(pred,X):9.4f} {nm:8.4f} {sn:7.2f}")
print("-"*66)
print("SEED-IV 4x reference (per-channel): IDW 0.8385 | spline 0.7989 |")
print("                                    nearest 0.7928 | diffusion 0.6309")
print("\nIf DEAP 2x interpolation scores MUCH higher than SEED-IV 4x, the gap a")
print("learned model must close is even smaller at 2x.  If notably LOWER, then")
print("2x leaves headroom that 4x does not.")
