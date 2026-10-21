"""Benchmark on a self-describing NPZ (DEAP or Localize-MI): every method on
the SAME held-out windows.

    python local_test/benchmarks/bench_npz_stad.py --npz .../deap_prc1.npz --lr_channels 16
    python local_test/benchmarks/bench_npz_stad.py --npz .../deap_prc1.npz --lr_channels 16 \
        --mae .../mae32/fold_0/best_model.pth --stad .../stad_lr16/best_gen_stad_model.pth

Rows: nearest electrode, IDW (k=4), spherical spline, STAD teacher-forced
(ground truth visible -- transparency only), STAD one-shot (t=900, K=8),
STAD 50-step DDIM (the paper's sampler).

Scoring uses RECORDED channels only: channels that preprocessing repaired by
spline are excluded, since their "truth" is itself an interpolation.
  PCC_miss  per-channel temporal PCC over the unobserved channels (headline:
            on observed channels the baselines copy the input exactly)
  PCC_all   per-channel temporal PCC over all channels
  NMSE/SNR  over the unobserved channels
"""
import sys, argparse, json, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "res_stad"))
from dataset import npz_sr_data
from anchors import linear_bases

p = argparse.ArgumentParser()
p.add_argument('--npz', required=True)
p.add_argument('--lr_channels', type=int, required=True)
p.add_argument('--mae', default='')
p.add_argument('--stad', default='', help='omit to run the baselines only')
p.add_argument('--split', default='test', choices=['val', 'test'])
p.add_argument('--n', type=int, default=1024, help='windows to score (0 = all)')
p.add_argument('--batch', type=int, default=32)
p.add_argument('--residual_base', choices=['none', 'idw', 'spline', 'ridge'], default='none',
               help='anchor the checkpoint was trained with; read from base_W.npy next to it')
p.add_argument('--skip_ridge', action='store_true')
p.add_argument('--skip_spline', action='store_true')
p.add_argument('--skip_ddim', action='store_true')
p.add_argument('--multi_k', type=int, default=4,
               help='chains averaged in the multi-step row (0 = skip it and the blend)')
p.add_argument('--val_n', type=int, default=256, help='validation windows used to pick the blend weight')
p.add_argument('--save_pred', default='',
               help='write every method\'s reconstruction of the scored windows to this .npz '
                    '(for downstream classification)')
p.add_argument('--out_json', default='')
a = p.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
meta = npz_sr_data.load_meta(a.npz)
names, pos_m = meta['names'], meta['positions']
C = len(names)
ds = npz_sr_data.NPZSTADDataset(a.npz, a.split, a.lr_channels)
lr_idx = ds.lr_indices
is_miss = np.ones(C, bool); is_miss[lr_idx] = False
miss_t = torch.tensor(is_miss, device=dev)
dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False)
batches, seen = [], 0
for b in dl:
    batches.append(b); seen += b['lr'].shape[0]
    if a.n and seen >= a.n: break
print(f"split={a.split} subjects={meta['split'][a.split]} windows={seen} "
      f"C={C} observed={a.lr_channels} missing={int(is_miss.sum())}")

pos = pos_m / np.abs(pos_m).max()
d = np.linalg.norm(pos[:, None, :] - pos[lr_idx][None, :, :], axis=-1)
nn_spatial = d.argmin(axis=1)
k = 4
order = np.argsort(d, axis=1)[:, :k]
w = 1.0 / np.maximum(np.take_along_axis(d, order, axis=1), 1e-6)
w = w / w.sum(axis=1, keepdims=True)
wt = torch.tensor(w, device=dev, dtype=torch.float32)
ot = torch.tensor(order, device=dev, dtype=torch.long)


def idw(lr):
    return (lr[:, ot.reshape(-1), :].reshape(lr.shape[0], C, k, -1)
            * wt[None, :, :, None]).sum(2)


def scores(pred, targ, valid, eps=1e-8):
    p_ = pred - pred.mean(-1, keepdim=True); t_ = targ - targ.mean(-1, keepdim=True)
    r = (p_ * t_).sum(-1) / torch.sqrt((p_.pow(2).sum(-1) + eps) * (t_.pow(2).sum(-1) + eps))
    m_all = valid.float(); m_miss = (valid & miss_t[None]).float()
    err = (pred - targ).pow(2).mean(-1); pw = targ.pow(2).mean(-1)
    mse = (err * m_miss).sum(1) / m_miss.sum(1).clamp(min=1)
    sp = (pw * m_miss).sum(1) / m_miss.sum(1).clamp(min=1)
    pf = pred.reshape(len(pred), -1); tf = targ.reshape(len(targ), -1)
    pf = pf - pf.mean(1, keepdim=True); tf = tf - tf.mean(1, keepdim=True)
    glob = ((pf * tf).sum(1) / torch.sqrt((pf.pow(2).sum(1) + eps) * (tf.pow(2).sum(1) + eps)))
    return dict(pcc_glob=(glob.sum().item(), len(glob)),
                pcc_all=((r * m_all).sum().item(), m_all.sum().item()),
                pcc_miss=((r * m_miss).sum().item(), m_miss.sum().item()),
                nmse=((mse / (sp + eps)).sum().item(), len(mse)),
                snr=((10 * torch.log10((sp + eps) / (mse + eps))).sum().item(), len(mse)))


rows = []
preds = {}
def add(label, fn):
    tot = {}
    keep_pred = []
    t0 = time.time()
    for b in batches:
        torch.manual_seed(0)
        sr = b['sr'].to(dev).float(); lr = b['lr'].to(dev).float()
        with torch.no_grad():
            pred = fn(b, lr, sr).float()
        if a.save_pred:
            keep_pred.append(pred.cpu().numpy().astype(np.float16))
        for key, (s, n) in scores(pred, sr, b['valid'].to(dev)).items():
            ts, tn = tot.get(key, (0.0, 0.0)); tot[key] = (ts + s, tn + n)
    rows.append((label, *[tot[k][0] / max(tot[k][1], 1)
                          for k in ('pcc_glob', 'pcc_all', 'pcc_miss', 'nmse', 'snr')]))
    if a.save_pred:
        preds[label] = np.concatenate(keep_pred)
    print(f"  done: {label}  ({time.time() - t0:.0f}s)")


add("nearest electrode (3-D)", lambda b, lr, sr: lr[:, nn_spatial, :])
add("IDW (k=4)", lambda b, lr, sr: idw(lr))

if not a.skip_spline:
    # The observed set is fixed, so spline interpolation is one linear map:
    # compute it once by interpolating an identity signal.
    import mne
    mne.set_log_level('ERROR')
    info = mne.create_info(names, float(meta['fs']), "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, pos_m)), coord_frame="head"))
    eye = np.zeros((C, len(lr_idx))); eye[lr_idx, np.arange(len(lr_idx))] = 1.0
    raw = mne.io.RawArray(eye, info, verbose=False)
    raw.info["bads"] = [names[i] for i in np.where(is_miss)[0]]
    raw.interpolate_bads(mode="accurate", reset_bads=True, verbose=False)
    S = torch.tensor(raw.get_data(), device=dev, dtype=torch.float32)   # (C, n_lr)
    add("spherical spline", lambda b, lr, sr: torch.einsum('cl,blt->bct', S, lr))

if not a.skip_ridge:
    R = torch.tensor(linear_bases.ridge_matrix(a.npz, lr_idx), device=dev, dtype=torch.float32)
    add("ridge (linear map fitted on train subjects)",
        lambda b, lr, sr: torch.einsum('cl,blt->bct', R, lr))

if a.stad:
    from train_fixed_montage import load_mae_from_kfold
    from diffusion.stad_model import STADModel
    mae, mcfg = load_mae_from_kfold(a.mae, device=dev, freeze_encoder=True)
    model = STADModel(mae_encoder=mae, lr_channels=a.lr_channels,
                      hr_channels=mcfg['in_chans'], sr_channels=C,
                      latent_dim=mcfg['embed_dim'], lr_channel_indices=lr_idx,
                      device=dev, channel_positions=pos_m,
                      seq_len=mcfg['time_len']).to(dev)
    ck = torch.load(a.stad, map_location=dev, weights_only=False)
    missing, _ = model.load_state_dict(ck.get('model_state_dict', ck), strict=False)
    assert not missing, f"checkpoint lacks weights: {missing[:5]}"
    print(f"loaded {a.stad} (epoch {ck.get('epoch')}, "
          f"latent_scale {float(model.latent_scale):.4f})")
    model.eval()
    if a.residual_base == 'none':
        base = lambda lr: None
    else:
        wf = Path(a.stad).parent / 'base_W.npy'
        Wb = np.load(wf) if wf.exists() else linear_bases.build(a.residual_base, a.npz, lr_idx)
        Bm = linear_bases.LinearBase(Wb, device=dev)
        base = lambda lr: Bm(lr)
        print(f"residual anchor: {a.residual_base} ({'from ' + str(wf) if wf.exists() else 'rebuilt'})")
    add("STAD teacher-forced (sees answer)",
        lambda b, lr, sr: model(lr, sr, sr, bad_channel_mask=b['bad_mask'].to(dev),
                                base=base(lr))[1])
    add("STAD one-shot (t=900, K=8)",
        lambda b, lr, sr: model.sample_sr_oneshot(lr, t_start=900, n_samples=8,
                                                  bad_channel_mask=b['bad_mask'].to(dev),
                                                  base=base(lr)))
    if not a.skip_ddim:
        add("STAD 50-step DDIM (paper sampler)",
            lambda b, lr, sr: model.sample_sr(lr, num_inference_steps=50, ddim=True, eta=0.0,
                                              bad_channel_mask=b['bad_mask'].to(dev))
            + (base(lr) if a.residual_base != 'none' else 0))

    if a.multi_k > 0:
        # Multi-step diffusion (50 DDIM steps per chain), K chains averaged.
        def multi(b, lr):
            return model.sample_sr_multi(lr, num_inference_steps=50, n_samples=a.multi_k,
                                         bad_channel_mask=b['bad_mask'].to(dev), base=base(lr))
        cache = {}
        def multi_test(b, lr, sr):
            key = id(b)
            if key not in cache:
                cache[key] = multi(b, lr).float()
            return cache[key]
        add(f"STAD 50-step DDIM, {a.multi_k} chains averaged", multi_test)

        # Blend with the ridge estimate: out = ridge + alpha * (stad - ridge).
        # alpha is chosen on the VALIDATION subjects from a grid that includes
        # 0, so on validation the blend can never score below ridge alone.
        # The test set is only used for the final report.
        if a.residual_base != 'none':
            # Blend against the anchor the model was trained on, not ridge.
            anchor_name, anchor_fn = a.residual_base, base
        else:
            if 'R' not in globals():
                R = torch.tensor(linear_bases.ridge_matrix(a.npz, lr_idx, verbose=False),
                                 device=dev, dtype=torch.float32)
            anchor_name = 'ridge'
            anchor_fn = lambda lr: torch.einsum('cl,blt->bct', R, lr)
        ridge = anchor_fn
        vds = npz_sr_data.NPZSTADDataset(a.npz, 'val', a.lr_channels)
        vbat, vseen = [], 0
        for vb in torch.utils.data.DataLoader(vds, batch_size=a.batch, shuffle=False):
            vbat.append(vb); vseen += vb['lr'].shape[0]
            if vseen >= a.val_n: break
        grid = [i / 10 for i in range(11)]
        acc_s = {g: [0.0, 0.0] for g in grid}
        t0 = time.time()
        for vb in vbat:
            torch.manual_seed(0)
            lr = vb['lr'].to(dev).float(); sr = vb['sr'].to(dev).float()
            with torch.no_grad():
                st, rg = multi(vb, lr).float(), ridge(lr)
            for g in grid:
                s_, n_ = scores(rg + g * (st - rg), sr, vb['valid'].to(dev))['pcc_miss']
                acc_s[g][0] += s_; acc_s[g][1] += n_
        val_pcc = {g: v[0] / max(v[1], 1) for g, v in acc_s.items()}
        alpha = max(grid, key=lambda g: val_pcc[g])
        print(f"  blend weight on {vseen} val windows ({time.time() - t0:.0f}s): "
              + "  ".join(f"{g:.1f}:{val_pcc[g]:.4f}" for g in grid))
        print(f"  chose alpha={alpha:.1f} (0 = {anchor_name} only, 1 = STAD only)")
        add(f"{anchor_name} + {alpha:.1f} x (STAD multi-step - {anchor_name}), alpha from val",
            lambda b, lr, sr: ridge(lr) + alpha * (multi_test(b, lr, sr) - ridge(lr)))

hdr = f"{'method':>36} {'PCC_miss':>9} {'PCC_all':>8} {'PCC_glob':>9} {'NMSE':>8} {'SNR':>7}"
print("\n" + hdr); print("-" * len(hdr))
for r in sorted(rows, key=lambda x: -x[3]):
    print(f"{r[0]:>36} {r[3]:9.4f} {r[2]:8.4f} {r[1]:9.4f} {r[4]:8.4f} {r[5]:7.2f}")
print("-" * len(hdr))
print("recorded channels only; PCC_miss/PCC_all are per-channel temporal PCC "
      "(the form STAD and SRGDiff report); sorted by PCC_miss")
if a.save_pred:
    n_s = sum(len(b['lr']) for b in batches)
    extra = {}
    if ds.labels is not None:
        extra['labels'] = ds.labels[:n_s]
    if ds.trial_ids is not None:
        extra['trial_ids'] = ds.trial_ids[:n_s]
    keys = sorted(preds)
    np.savez(a.save_pred, methods=np.array(keys),
             ground_truth=ds.sr_samples[:n_s].astype(np.float16),
             observed_only=np.where(is_miss[None, :, None], 0, ds.sr_samples[:n_s]).astype(np.float16),
             subject_ids=ds.subject_ids[:n_s], lr_idx=lr_idx, channel_names=np.array(names),
             **{f"pred_{i}": preds[k] for i, k in enumerate(keys)}, **extra)
    print(f"saved reconstructions of {n_s} windows -> {a.save_pred}  (methods: {keys})")
if a.out_json:
    Path(a.out_json).write_text(json.dumps(
        dict(npz=a.npz, split=a.split, windows=seen, lr_channels=a.lr_channels, stad=a.stad,
             rows=[dict(zip(['method', 'pcc_glob', 'pcc_all', 'pcc_miss', 'nmse', 'snr'], r))
                   for r in rows]), indent=2))
