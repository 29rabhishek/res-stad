"""Interpolation baselines on Localize-MI, matched to SRGDiff's Table 1 setup.

SRGDiff (ICLR 2026) evaluates on Localize-MI at 4 ratios by dropping the
256-channel montage to 128/64/32/16 observed channels (their 2x/4x/8x/16x),
using 260 ms stimulus-locked windows, and reports (their Table 1, per-channel
PCC, subject-pooled):

    ESTformer   0.8061  0.7205  0.6867  0.6319
    STAD        0.8635  0.8194  0.7216  0.6694
    DDPMEEG     0.8516  0.8163  0.7306  0.6739
    SADI        0.8243  0.7391  0.6944  0.6554
    RDPI        0.8246  0.7396  0.7062  0.6549
    SRGDiff     0.9213  0.8854  0.8323  0.7322   (their own method)

None of the six methods above include a classical interpolation baseline.
This computes IDW on the SAME real data (real digitized 256-channel
positions, real 260ms stimulus windows) and reports it alongside those rows.

No training, no GPU. Runs on CPU.

NOTE ON COMPARABILITY: our channel selection (regular stride) will not exactly
match SRGDiff's undisclosed selection, our train/test subject split differs,
and 'bad' channels are handled per-run rather than via their (unstated)
cleaning.  This is an approximate replication, not an exact one -- report it
as such.
"""
import argparse, glob, os, re, numpy as np

def perchan_pcc(pred, targ, eps=1e-8):
    pc = pred - pred.mean(-1, keepdims=True)
    tc = targ - targ.mean(-1, keepdims=True)
    num = (pc*tc).sum(-1)
    den = np.sqrt((pc**2).sum(-1)+eps) * np.sqrt((tc**2).sum(-1)+eps)
    return float((num/den).mean())

def nmse_snr(pred, targ, eps=1e-8):
    mse = ((pred-targ)**2).mean(-1); sp = (targ**2).mean(-1)
    return float((mse/(sp+eps)).mean()), float((10*np.log10((sp+eps)/(mse+eps))).mean())

def load_subject(root, sub):
    """(channel_order, positions[256,3], good_mask[256], epochs[N,256,T])."""
    eeg_dir = os.path.join(root, 'derivatives', 'epochs', sub, 'eeg')
    elec_f = glob.glob(os.path.join(eeg_dir, f'{sub}_task-seegstim_electrodes.tsv'))
    assert elec_f, f"no scalp electrode file for {sub}"
    names, pos = [], []
    with open(elec_f[0]) as f:
        header = f.readline().strip().split('\t')
        ix, iy, iz, iname = header.index('x'), header.index('y'), header.index('z'), header.index('name')
        for line in f:
            parts = line.rstrip('\n').split('\t')
            names.append(parts[iname])
            pos.append([float(parts[ix]), float(parts[iy]), float(parts[iz])])
    pos = np.asarray(pos)
    order = {n: i for i, n in enumerate(names)}

    run_files = sorted(glob.glob(os.path.join(eeg_dir, f'{sub}_task-seegstim_run-*_epochs.npy')))
    all_ep, good_votes = [], np.zeros(len(names), dtype=int)
    for rf in run_files:
        run = re.search(r'run-(\d+)', rf).group(1)
        ch_f = os.path.join(eeg_dir, f'{sub}_task-seegstim_run-{run}_channels.tsv')
        with open(ch_f) as f:
            h = f.readline().strip().split('\t')
            i_name, i_stat = h.index('name'), h.index('status')
            good = np.ones(len(names), dtype=bool)
            for line in f:
                p = line.rstrip('\n').split('\t')
                idx = order.get(p[i_name])
                if idx is not None and p[i_stat].lower() != 'good':
                    good[idx] = False
        good_votes += good.astype(int)
        ep = np.load(rf)                      # (trials, 256, T)
        all_ep.append(ep)
    epochs = np.concatenate(all_ep, axis=0)
    good_mask = good_votes == len(run_files)   # good in every run
    return names, pos, good_mask, epochs

p = argparse.ArgumentParser()
p.add_argument('--root', default='/DATA/EEG-MTP/Localize-MI')
p.add_argument('--subjects', default='sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07')
p.add_argument('--n_per_subject', type=int, default=80)
p.add_argument('--k', type=int, default=4)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--all_channels', action='store_true',
               help='use ALL 256 channels, not just ones good in every run -- '
                    'tests whether the good-channel filter is inflating IDW')
a = p.parse_args()
rng = np.random.default_rng(a.seed)

# SRGDiff's four ratios on 256 channels: 2x/4x/8x/16x -> 128/64/32/16 observed
ratios = [('2x', 128), ('4x', 64), ('8x', 32), ('16x', 16)]

results = {lab: [] for lab, _ in ratios}
subs = a.subjects.split(',')
total_windows = 0
for sub in subs:
    try:
        names, pos, good_mask, epochs = load_subject(a.root, sub)
    except Exception as e:
        print(f"  {sub}: skipped ({type(e).__name__}: {e})"); continue

    n_take = min(a.n_per_subject, epochs.shape[0])
    idx = rng.choice(epochs.shape[0], size=n_take, replace=False)
    X = epochs[idx].astype(np.float64)          # (n_take, 256, T)

    # channels.tsv declares units='V' (volts).  Raw EEG in volts has power
    # ~1e-10 to 1e-12 V^2 -- far below nmse_snr's eps=1e-8, which silently
    # dominated both numerator and denominator and produced NMSE near 0 and
    # SNR near 0 dB regardless of reconstruction quality.  PCC was unaffected
    # (its formula sums over all T=2081 samples before adding eps, so the
    # real term stays above the constant; NMSE/SNR average, so they don't).
    # Convert volts -> microvolts: a pure scale factor, so PCC is identical
    # either way (correlation is scale-invariant) -- only NMSE/SNR change.
    raw_std = float(X.std())
    X = X * 1e6
    if sub == subs[0]:
        print(f"    [units check] raw signal std = {raw_std:.3e}  "
              f"(consistent with volts: EEG is normally 1-100 uV = 1e-6 to "
              f"1e-4 V) -> scaling to microvolts for NMSE/SNR")
    good_idx = (np.arange(len(good_mask)) if a.all_channels
                else np.where(good_mask)[0])
    print(f"  {sub}: {epochs.shape[0]} epochs total, using {n_take}, "
          f"{len(good_idx)}/256 channels good in all runs")
    if len(good_idx) < max(n for _, n in ratios) + a.k:
        print(f"    too few good channels, skipping"); continue

    pos_g = pos[good_idx]
    X_g = X[:, good_idx, :]
    C = X_g.shape[1]
    total_windows += n_take

    for lab, n_obs in ratios:
        if n_obs >= C:
            continue
        lr_idx = np.linspace(0, C - 1, n_obs, dtype=int)   # evenly spread selection
        d = np.linalg.norm(pos_g[:, None, :] - pos_g[lr_idx][None, :, :], axis=-1)
        order_k = np.argsort(d, axis=1)[:, :a.k]
        w = 1.0 / np.maximum(np.take_along_axis(d, order_k, axis=1), 1e-9)
        w = w / w.sum(1, keepdims=True)
        lr = X_g[:, lr_idx, :]
        pred = (lr[:, order_k.reshape(-1), :].reshape(n_take, C, a.k, -1)
                * w[None, :, :, None]).sum(2)
        # Score per subject: channel COUNT differs across subjects (good_mask
        # varies), so predictions can't be concatenated across subjects --
        # only metrics can be pooled.
        pcc = perchan_pcc(pred, X_g)
        nm, sn = nmse_snr(pred, X_g)
        results[lab].append((pcc, nm, sn, n_take))

print(f"\ntotal windows pooled: {total_windows}\n")
print(f"{'ratio':>6} {'n_obs':>6} {'IDW PCC_chan':>13} {'NMSE':>8} {'SNR':>7}   SRGDiff Table 1 (published)")
print("-"*95)
published = {
    '2x':  dict(ESTformer=0.8061, STAD=0.8635, DDPMEEG=0.8516, SADI=0.8243, RDPI=0.8246, SRGDiff=0.9213),
    '4x':  dict(ESTformer=0.7205, STAD=0.8194, DDPMEEG=0.8163, SADI=0.7391, RDPI=0.7396, SRGDiff=0.8854),
    '8x':  dict(ESTformer=0.6867, STAD=0.7216, DDPMEEG=0.7306, SADI=0.6944, RDPI=0.7062, SRGDiff=0.8323),
    '16x': dict(ESTformer=0.6319, STAD=0.6694, DDPMEEG=0.6739, SADI=0.6554, RDPI=0.6549, SRGDiff=0.7322),
}
n_obs_map = dict(ratios)
for lab, n_obs in ratios:
    rows = results[lab]
    if not rows:
        print(f"{lab:>6} {n_obs:6d}   (no data)"); continue
    # Windows-weighted average across subjects (each contributed n_take windows).
    weights = np.array([r[3] for r in rows], dtype=float)
    weights /= weights.sum()
    pcc = float(np.sum([r[0] for r in rows] * weights))
    nm  = float(np.sum([r[1] for r in rows] * weights))
    sn  = float(np.sum([r[2] for r in rows] * weights))
    pub = published[lab]
    beats = [k for k, v in pub.items() if pcc > v]
    print(f"{lab:>6} {n_obs:6d} {pcc:13.4f} {nm:8.4f} {sn:7.2f}   "
          f"beats: {', '.join(beats) if beats else '(none)'}  "
          f"| all: {pub}")
print("-"*95)
print("\nIf IDW's PCC exceeds any published method's PCC at the same ratio, that")
print("method is beaten by a formula with zero training on the field's own")
print("published benchmark.  Caveat: channel selection, split, and cleaning are")
print("not guaranteed identical to SRGDiff's -- report as an approximate check,")
print("not an exact reproduction.")
