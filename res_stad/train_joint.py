"""Joint multi-dataset training: MAE pretraining, Res-STAD training, evaluation.

    # 0. data: preprocessing/datasets/*_to_pt.py  (one tree for all datasets, see preprocessing/README.md)
    # 1. channel-agnostic MAE on every dataset
    python res_stad/train_joint.py mae  --pt_root outputs/pt --out outputs/joint/mae --epochs 50
    # 2. Res-STAD on top of the frozen MAE
    python res_stad/train_joint.py stad --pt_root outputs/pt --mae outputs/joint/mae/best.pt \
        --out outputs/joint/stad --epochs 50 --ratios 4 8
    # 3. per-dataset report (model vs IDW), optionally on a subset of datasets
    python res_stad/train_joint.py eval --pt_root outputs/pt --ckpt outputs/joint/stad/best.pt --split test

Metrics are computed per dataset on the channels that were NOT observed and were
recorded (not repaired by PrC-1).

Logging (both training stages), all in --out:
    train.log       timestamped text            metrics.jsonl  one JSON record per log/val/epoch
    runs.jsonl      one line per (re)start: git commit, device, full args      --wandb PROJECT  also logs to wandb
Checkpoints, all in --out:
    best.pt         best validation score (what `stad --mae` and `eval --ckpt` read)
    last.pt         full training state, written every --ckpt_steps steps and at every epoch end
Resume: add --resume to ANY command line and it continues from <out>/last.pt (or starts fresh if there is
none), restoring weights, optimizer, LR schedule, step counter, best score and every RNG stream, so an
interrupted run continues the same batch sequence.  Model-structure flags are taken from the checkpoint;
--epochs may be raised (the cosine schedule is recomputed for the new length).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors.baselines import SplineBaseline, nearest_electrode
from anchors.idw_pos import idw
from dataset.pt_joint_data import JointBatchSampler, JointPTDataset
from diffusion.stad_joint import JointSTAD
from losses.mfe_profile_loss import MFEProfileLoss
from mae.mae_pos import PosMAE
from utils.run_logger import RunLogger
from utils.train_safety import DivergenceMonitor, EMA, Snapshots, SpikeGuard

MAE_STRUCT = ("patch", "dim", "mae_depth", "heads", "latent_dim")
STAD_STRUCT = MAE_STRUCT + ("stc_layers", "den_layers", "harmonics")


def to_dev(b, dev):
    return {k: v.to(dev) for k, v in b.items()}


def loaders(a, split, ratios, shuffle=None):
    ds = JointPTDataset(a.pt_root, split, a.datasets, ratios=ratios, seed=a.seed)
    sm = JointBatchSampler(ds, a.batch_size, alpha=a.alpha, seed=a.seed, shuffle=shuffle)
    return ds, DataLoader(ds, batch_sampler=sm, num_workers=0)


def val_loaders(a, split, ratios):
    """One dataset load, one deterministic loader per ratio -> {ratio: DataLoader}."""
    ds = JointPTDataset(a.pt_root, split, a.datasets, ratios=tuple(ratios), seed=a.seed)
    return {r: DataLoader(ds, batch_sampler=JointBatchSampler(ds, a.batch_size, alpha=a.alpha, seed=a.seed,
                                                              shuffle=False, ratio=r), num_workers=0) for r in ratios}


def autocast(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()


@contextmanager
def seeded(dev, seed):
    """Run a block with its own RNG seed and leave the global RNG untouched (fixed validation masks / noise)."""
    devs = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(seed)
        yield


def pcc(p, t, w):
    """mean per-channel Pearson over time, weighted by w (B,C) in {0,1}."""
    p = p - p.mean(-1, keepdim=True); t = t - t.mean(-1, keepdim=True)
    r = (p * t).sum(-1) / (p.norm(dim=-1) * t.norm(dim=-1) + 1e-8)
    return (r * w).sum() / w.sum().clamp_min(1), w.sum()


def score(pred, b, w=None):
    """-> (pcc_sum, nmse_sum, n_channels, psnr_sum) over the UNOBSERVED, RECORDED channels (or over the channels w marks).
    Every metric is computed per channel and window (T samples) and summed over (window, channel) pairs, so dividing
    by n_channels gives a micro-average:
      PCC   Pearson correlation over time
      NMSE  sum((pred-true)^2) / sum(true^2)
      PSNR  10 log10(peak^2 / MSE) in dB, peak = max|true| of that channel in that window"""
    if w is None:
        w = b["valid"].clone()
        w.scatter_(1, b["lr_idx"], 0.0)
    r, n = pcc(pred, b["sr"], w)
    e = ((pred - b["sr"]) ** 2).sum(-1) / (b["sr"] ** 2).sum(-1).clamp_min(1e-8)
    mse = ((pred - b["sr"]) ** 2).mean(-1).clamp_min(1e-12)
    psnr = 10 * torch.log10(b["sr"].abs().amax(-1).pow(2).clamp_min(1e-12) / mse)
    return r * n, (e * w).sum(), n, (psnr * w).sum()


def pcc_loss(pred, tgt, w):
    """1 - mean per-channel Pearson over time, weighted by w (B,C)."""
    return 1.0 - pcc(pred, tgt, w)[0]


def mfe_loss(fn, pred, tgt, valid, n_channels):
    """Mean MFE over a random subset of channels recorded in every sample of the batch
    (repaired channels would score the spline, not the brain).  Unbiased estimate of the
    full-channel mean, as in train_fixed_montage.mfe_over_channels."""
    cand = torch.nonzero(valid.min(0).values > 0).flatten().tolist()
    if not cand:
        return pred.new_zeros(())
    pick = [cand[i] for i in torch.randperm(len(cand))[:n_channels or len(cand)].tolist()]
    acc = sum(fn(pred[:, c:c + 1], tgt[:, c:c + 1].detach()) for c in pick) / len(pick)
    return acc.clamp(0, 5.0)


def mfe_weight(a, ep):
    """Same warm-up as the single-dataset trainer: off, then linear ramp, then full."""
    if ep < a.mfe_start:
        return 0.0
    return a.mfe_weight * min(1.0, (ep - a.mfe_start) / max(a.mfe_ramp, 1))


def build_mae(a):
    return PosMAE(a.patch, a.dim, a.mae_depth, a.heads, latent_dim=a.latent_dim)


# ---------------------------------------------------------------------------
# training infrastructure shared by both stages
# ---------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def cosine_warmup(total, warmup, min_ratio):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return f


def get_rng(tl, ds):
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                py=random.getstate(), np=np.random.get_state(),
                sampler=tl.batch_sampler.rng.getstate(), ds=ds.rng.getstate())


def set_rng(r, tl, ds):
    torch.set_rng_state(r["torch"])
    if r["cuda"] is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(r["cuda"])
        except Exception:
            pass                                          # different GPU count: CUDA streams restart, CPU ones stay exact
    random.setstate(r["py"]); np.random.set_state(r["np"])
    tl.batch_sampler.rng.setstate(r["sampler"]); ds.rng.setstate(r["ds"])


def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)                                 # a kill mid-write can never corrupt last.pt


def load_last(a, out, stage, log):
    path = Path(a.resume_from) if a.resume_from else (Path(out) / "last.pt" if a.resume else None)
    if path is None:
        return None
    if not path.exists():
        if a.resume_from:
            raise SystemExit(f"--resume_from {path}: no such file")
        log.warn(f"--resume given but {path} does not exist: starting a fresh run")
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("stage") != stage:
        raise SystemExit(f"{path} is a '{ck.get('stage')}' checkpoint, not '{stage}'")
    log.info(f"resuming from {path}: epoch {ck['epoch']} + {ck['step_in_epoch']} steps, global step {ck['gstep']}")
    return ck


def fit(a, dev, log, stage, out, model, params, ds, tl, train_step, validate, wd, ck=None):
    """Shared epoch loop.  train_step(batch, epoch) -> {'loss': total, <name>: scalar tensors};
    validate() -> {'sel': float, 'higher': bool, 'metrics': {flat floats}, 'text': str}."""
    out = Path(out)
    spe = min(len(tl), a.max_steps) if a.max_steps else len(tl)          # steps per epoch
    total = a.epochs * spe
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=wd)
    sched = (torch.optim.lr_scheduler.LambdaLR(opt, cosine_warmup(total, a.warmup_steps, a.min_lr_ratio))
             if a.sched == "cosine" else None)
    ep0 = skip = gstep = skipped = nsum = 0
    best, best_ep, sums = None, -1, {}
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None and ck.get("sched"):
            sched.load_state_dict(ck["sched"])
        ep0, skip, gstep = ck["epoch"], ck["step_in_epoch"], ck["gstep"]
        best, best_ep = ck["best"], ck["best_epoch"]
        sums, nsum, skipped = ck["sums"], ck["nsum"], ck["skipped"]
    ema = EMA(params, a.ema) if getattr(a, "ema", 0) else None            # weights used for validation / best.pt / eval
    if ema is not None and ck and ck.get("ema"):
        ema.load_state_dict(ck["ema"])
    guard = SpikeGuard(a.spike_factor) if getattr(a, "spike_factor", 0) else None
    snaps = Snapshots(out, a.snapshot_steps, a.keep_snapshots) if getattr(a, "snapshot_steps", 0) else None
    mon = DivergenceMonitor(a.diverge_ratio, warmup_steps=getattr(a, "diverge_warmup", 300)) if getattr(a, "diverge_ratio", 0) else None
    pending_rng = ck["rng"] if ck else None               # restored inside the epoch loop, see below
    n_par = sum(p.numel() for p in params)
    log.info(f"[{stage}] {n_par / 1e6:.2f}M trainable params | {spe} steps/epoch x {a.epochs} epochs = {total} steps | "
             f"lr {a.lr:g} {a.sched} (warmup {a.warmup_steps}, floor {a.min_lr_ratio:g}) | device {dev}")
    log.info(f"[{stage}] safeguards: ema {getattr(a, 'ema', 0)} | spike skip x{getattr(a, 'spike_factor', 0)} median | "
             f"snapshots every {getattr(a, 'snapshot_steps', 0)} | diverge stop at {getattr(a, 'diverge_ratio', 0)}x best loss")

    def save_last(epoch, step_in_epoch):
        save_atomic(dict(stage=stage, model=model.state_dict(), opt=opt.state_dict(),
                         sched=sched.state_dict() if sched else None,
                         epoch=epoch, step_in_epoch=step_in_epoch, gstep=gstep, best=best, best_epoch=best_ep,
                         sums={k: float(v) for k, v in sums.items()}, nsum=nsum, skipped=skipped,
                         ema=ema.state_dict() if ema is not None else None,
                         args=vars(a), rng=get_rng(tl, ds)), out / "last.pt")

    if ep0 >= a.epochs:
        log.info(f"already trained for {ep0} epochs (--epochs {a.epochs}); nothing to do")
        return
    for ep in range(ep0, a.epochs):
        model.train()
        if skip == 0:
            sums, nsum = {}, 0                            # a mid-epoch resume keeps the saved partial sums
        win, nwin, t_win = {}, 0, time.time()
        t_ep = time.time()
        # iter(DataLoader) draws one number from the GLOBAL torch RNG.  The saved state already contains that
        # draw when it was written mid-epoch, so the iterator must exist BEFORE the state is restored; for an
        # epoch-boundary state the draw still lies ahead, so restore first.  Either way the resumed run
        # spends exactly the draws the uninterrupted run would have.
        if pending_rng is not None and skip == 0:
            set_rng(pending_rng, tl, ds); pending_rng = None
        it = iter(tl)
        if pending_rng is not None:
            set_rng(pending_rng, tl, ds); pending_rng = None
        for i, b in enumerate(islice(it, spe - skip), start=skip):      # exactly the steps still owed: no extra fetch
            b = to_dev(b, dev)
            res = train_step(b, ep)
            loss = res["loss"]
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                log.warn(f"non-finite loss at step {gstep} (skipped batches so far: {skipped})")
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if guard is not None and guard.skip(float(gn)):
                opt.zero_grad(set_to_none=True)
                if guard.skipped <= 20 or guard.skipped % 100 == 0:
                    log.warn(f"skipped a step: grad norm {float(gn):.3g} (total skipped {guard.skipped})")
                continue
            opt.step()
            if sched is not None:
                sched.step()
            gstep += 1
            if ema is not None:
                ema.update()
            for k, v in res.items():
                v = v.detach().float()
                sums[k] = sums.get(k, 0) + v; win[k] = win.get(k, 0) + v
            sums["grad_norm"] = sums.get("grad_norm", 0) + gn.detach().float()
            win["grad_norm"] = win.get("grad_norm", 0) + gn.detach().float()
            nsum += 1; nwin += 1
            if gstep % a.log_every == 0:
                now = time.time()
                lr = opt.param_groups[0]["lr"]
                vals = {k: float(v) / nwin for k, v in win.items()}
                mem = {"gpu_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30} if dev.type == "cuda" else {}
                log.metrics("train", gstep, epoch=ep + 1, lr=lr, steps_per_s=nwin / max(now - t_win, 1e-9), **mem, **vals)
                log.info(f"[{stage}] ep {ep + 1}/{a.epochs} step {gstep}/{total} | " +
                         " ".join(f"{k} {v:.4f}" for k, v in vals.items()) +
                         f" | lr {lr:.2e} | {nwin / max(now - t_win, 1e-9):.2f} it/s" +
                         (f" | gpu {mem['gpu_mem_gb']:.1f} GB" if mem else ""))
                win, nwin, t_win = {}, 0, now
                if mon is not None and mon.update(gstep, vals["loss"], vals.get("grad_norm")):
                    log.warn(f"DIVERGED: loss {vals['loss']:.3f} (median of healthy windows {mon.ref:.3f}), grad norm "
                             f"{vals.get('grad_norm', float('nan')):.3g}: {mon.patience} bad windows in a row. Stopping; "
                             f"last.pt and the snapshots were NOT overwritten with this state.")
                    log.metrics("diverged", gstep, loss=vals["loss"], reference=mon.ref, grad_norm=vals.get("grad_norm", 0.0))
                    log.close()
                    sys.exit(3)
            healthy = mon is None or mon.healthy
            if a.ckpt_steps and gstep % a.ckpt_steps == 0 and healthy:
                save_last(ep, i + 1)
            if snaps is not None and healthy:
                snaps.maybe(gstep, lambda: dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None,
                                                 gstep=gstep, epoch=ep))
            if a.stop_after_steps and gstep >= a.stop_after_steps:
                save_last(ep, i + 1)
                log.info(f"stopping at step {gstep} (--stop_after_steps); resume with --resume")
                log.close()
                sys.exit(0)
        skip = 0
        avg = {k: float(v) / max(nsum, 1) for k, v in sums.items()}
        t_val = time.time()
        with (ema.swapped() if ema is not None else nullcontext()):           # validate (and save best.pt) with the EMA weights
            v = validate()
            better = best is None or (v["sel"] > best if v["higher"] else v["sel"] < best)
            if better:
                best, best_ep = v["sel"], ep + 1
                save_atomic(dict(model=model.state_dict(), args=vars(a), epoch=ep + 1, val=v["metrics"]), out / "best.pt")
        log.metrics("val", gstep, epoch=ep + 1, **v["metrics"])
        log.metrics("epoch", gstep, epoch=ep + 1, lr=opt.param_groups[0]["lr"], seconds=time.time() - t_ep,
                    val_seconds=time.time() - t_val, best=best, skipped=skipped,
                    spikes_skipped=guard.skipped if guard is not None else 0, **{f"train_{k}": x for k, x in avg.items()})
        log.info(f"[{stage}] ===== epoch {ep + 1}/{a.epochs} | train " +
                 " ".join(f"{k} {x:.4f}" for k, x in avg.items() if k != "grad_norm") + f" | val {v['text']} | "
                 f"best {best:.4f} @ ep {best_ep}{' *' if better else ''} | {time.time() - t_ep:.0f}s"
                 + (f" | spikes skipped {guard.skipped}" if guard is not None else ""))
        if mon is None or mon.healthy:
            save_last(ep + 1, 0)
    log.info(f"[{stage}] finished: best {best:.4f} at epoch {best_ep}; logs in {out}")


def make_logger(a, stage, resumed_hint):
    out = Path(a.out)
    return RunLogger(out, stage, vars(a), wandb_project=a.wandb, run_name=a.run_name, resumed=resumed_hint)


# ---------------------------------------------------------------------------
# MAE stage
# ---------------------------------------------------------------------------
def masked_pcc(pred, tok, mask, C, N):
    """Pearson over the masked tokens of each channel, split by how much of the channel was hidden.
    -> (sum_full, n_full, sum_partial, n_partial); 'full' = every token of the channel masked, i.e. the
    channel is reconstructed purely from the others (the super-resolution case)."""
    B, _, P = tok.shape
    p, t = pred.reshape(B, C, N, P), tok.reshape(B, C, N, P)
    m = mask.reshape(B, C, N)
    w = m[..., None]
    cnt = w.sum((2, 3)) * P
    mp = (p * w).sum((2, 3)) / cnt.clamp_min(1)
    mt = (t * w).sum((2, 3)) / cnt.clamp_min(1)
    pc, tc = (p - mp[..., None, None]) * w, (t - mt[..., None, None]) * w
    r = (pc * tc).sum((2, 3)) / ((pc.pow(2).sum((2, 3)) * tc.pow(2).sum((2, 3))).sqrt() + 1e-8)
    full = m.min(-1).values > 0
    part = (~full) & (cnt > 0)
    return r[full].sum().item(), int(full.sum()), r[part].sum().item(), int(part.sum())


@torch.no_grad()
def mae_validate(m, dl, dev, a):
    """Masked-token MSE per dataset with FIXED masks (seeded), next to the 'predict zero' reference."""
    m.eval()
    acc, cnt = {}, {}
    cap = a.val_batches or 0
    names = dl.dataset.datasets
    with seeded(dev, a.val_seed):
        for b in dl:
            d = names[int(b["dataset_id"][0])]
            if cap and cnt.get(d, 0) >= cap:
                if all(cnt.get(x, 0) >= cap for x in names):
                    break
                continue
            cnt[d] = cnt.get(d, 0) + 1
            b = to_dev(b, dev)
            loss, pred, mask = m(b["sr"], b["pos"], a.mask_ratio, a.channel_prob)
            tok, N = m.patchify(b["sr"])
            zero = (((tok ** 2).mean(-1) * mask).sum() / mask.sum().clamp_min(1)).item()
            sf, nf, sp, np_ = masked_pcc(pred.float(), tok, mask, b["sr"].shape[1], N)
            r = acc.setdefault(d, np.zeros(7))
            r += [loss.item(), zero, sf, nf, sp, np_, 1]
    metrics, parts = {}, []
    for d, r in acc.items():
        nb = r[6]
        metrics[f"loss/{d}"] = r[0] / nb
        metrics[f"zero_ref/{d}"] = r[1] / nb
        metrics[f"pcc_full/{d}"] = r[2] / max(r[3], 1)
        metrics[f"pcc_partial/{d}"] = r[4] / max(r[5], 1)
        parts.append(f"{d} {r[0] / nb:.3f}(zero {r[1] / nb:.2f}, pccF {r[2] / max(r[3], 1):.2f})")
    ds_ = list(acc)
    metrics["loss_mean"] = float(np.mean([metrics[f"loss/{d}"] for d in ds_]))
    metrics["zero_ref_mean"] = float(np.mean([metrics[f"zero_ref/{d}"] for d in ds_]))
    metrics["pcc_full_mean"] = float(np.mean([metrics[f"pcc_full/{d}"] for d in ds_]))
    return dict(sel=metrics["loss_mean"], higher=False, metrics=metrics,
                text=f"loss {metrics['loss_mean']:.4f} (zero-pred {metrics['zero_ref_mean']:.3f}, "
                     f"pcc_full {metrics['pcc_full_mean']:.3f}) [" + "; ".join(parts) + "]")


def run_mae(a, dev):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = make_logger(a, "mae", bool(a.resume or a.resume_from))
    ck = load_last(a, out, "mae", log)
    if ck:
        for k in MAE_STRUCT:
            setattr(a, k, ck["args"][k])
    else:
        seed_everything(a.seed)
    ds, tl = loaders(a, "train", (1,))
    _, vl = loaders(a, "val", (1,), shuffle=False)
    m = build_mae(a).to(dev)

    def step(b, ep):
        with autocast(dev):
            loss, _, _ = m(b["sr"], b["pos"], a.mask_ratio, a.channel_prob)
        return dict(loss=loss)

    fit(a, dev, log, "mae", out, m, list(m.parameters()), ds, tl, step, lambda: mae_validate(m, vl, dev, a),
        wd=0.05, ck=ck)
    log.close()


# ---------------------------------------------------------------------------
# STAD stage
# ---------------------------------------------------------------------------
def measure_scale(model, dl, dev, n=8):
    zs = []
    with torch.no_grad():
        for i, b in enumerate(dl):
            b = to_dev(b, dev)
            zs.append(model.mae.encode_latent(b["sr"] - model.anchor(b), b["pos"]).flatten())
            if i + 1 >= n: break
    return float(1.0 / torch.cat(zs).std())


@torch.no_grad()
def evaluate(model, dl, dev, a, cap=0, baselines=("idw",), steps=None, stride=1):
    """Per-dataset PCC / NMSE of the model and of classical baselines on unobserved, recorded channels.
    baselines: any of 'idw', 'nearest', 'spline'.  cap = batches per dataset (0 = all).
    Sampling noise is seeded, so repeated calls agree."""
    model.eval()
    spline = SplineBaseline() if "spline" in baselines else None
    acc, cnt = {}, {}
    names = dl.dataset.datasets
    with seeded(dev, a.val_seed):
        for bi, b in enumerate(dl):
            if stride > 1 and bi % stride:                # every stride-th batch: files are in subject order, so this spans all subjects
                continue
            d = names[int(b["dataset_id"][0])]
            if cap and cnt.get(d, 0) >= cap:
                if all(cnt.get(x, 0) >= cap for x in names):
                    break
                continue
            cnt[d] = cnt.get(d, 0) + 1
            b = to_dev(b, dev)
            preds = {"model": model.sample(b, steps or a.steps, oneshot_t=a.oneshot_t, n_samples=a.n_samples)}
            if "idw" in baselines:
                preds["idw"] = model.anchor(b)
            if "nearest" in baselines:
                preds["nearest"] = nearest_electrode(b["lr"], b["lr_pos"], b["pos"])
            if spline is not None:
                preds["spline"] = spline(b)
            r = acc.setdefault(d, {})
            for name, pred in preds.items():
                sc = score(pred, b)
                r.setdefault(name, np.zeros(4)).__iadd__([sc[0].item(), sc[1].item(), sc[2].item(), sc[3].item()])
    out = {}
    for d, r in acc.items():
        n = r["model"][2]
        e = dict(pcc=r["model"][0] / n, nmse=r["model"][1] / n, psnr=r["model"][3] / n, batches=cnt[d])
        for name in r:
            if name != "model":
                e[f"{name}_pcc"], e[f"{name}_nmse"] = r[name][0] / r[name][2], r[name][1] / r[name][2]
                e[f"{name}_psnr"] = r[name][3] / r[name][2]
        if "idw" in r:
            e["gain"] = e["pcc"] - e["idw_pcc"]
        e["gain_vs_best_baseline"] = e["pcc"] - max(e[f"{k}_pcc"] for k in r if k != "model")
        out[d] = e
    return out


def print_eval_table(res):
    """res: {ratio: {dataset: metrics}} -> readable table, one block per ratio and dataset."""
    for ratio, per_ds in res.items():
        for d, e in per_ds.items():
            print(f"\n{ratio}  {d}   ({e['batches']} batches)")
            print(f"  {'method':>9}  {'PCC_miss':>9}  {'NMSE':>7}  {'PSNR(dB)':>8}")
            rows = [("model", e["pcc"], e["nmse"], e["psnr"])] + [
                (k[:-4], e[k], e[k[:-4] + "_nmse"], e[k[:-4] + "_psnr"]) for k in e if k.endswith("_pcc") and k != "pcc"]
            for name, pc, nm, ps in sorted(rows, key=lambda r: -r[1]):
                print(f"  {name:>9}  {pc:9.4f}  {nm:7.4f}  {ps:8.2f}")
            print(f"  gain over best baseline: {e['gain_vs_best_baseline']:+.4f}")


def stad_validate(model, vls, dev, a):
    """vls: {ratio: val loader}.  Scores every training ratio (so best.pt is not chosen on one of them) with a
    short DDIM chain (--val_steps) and averages over ratios and datasets."""
    cap = a.val_batches if a.val_batches is not None else (a.max_eval_batches or 25)
    metrics, parts = {}, []
    for r, vl in vls.items():
        res = evaluate(model, vl, dev, a, cap, steps=a.val_steps)
        for d, e in res.items():
            metrics.update({f"x{r}/pcc/{d}": e["pcc"], f"x{r}/idw_pcc/{d}": e["idw_pcc"], f"x{r}/gain/{d}": e["gain"],
                            f"x{r}/nmse/{d}": e["nmse"], f"x{r}/idw_nmse/{d}": e["idw_nmse"],
                            f"x{r}/psnr/{d}": e["psnr"], f"x{r}/idw_psnr/{d}": e["idw_psnr"]})
        metrics[f"x{r}/pcc_mean"] = float(np.mean([e["pcc"] for e in res.values()]))
        metrics[f"x{r}/idw_pcc_mean"] = float(np.mean([e["idw_pcc"] for e in res.values()]))
        metrics[f"x{r}/gain_mean"] = metrics[f"x{r}/pcc_mean"] - metrics[f"x{r}/idw_pcc_mean"]
        parts.append(f"x{r} {metrics[f'x{r}/pcc_mean']:.3f} vs idw {metrics[f'x{r}/idw_pcc_mean']:.3f} "
                     f"({metrics[f'x{r}/gain_mean']:+.3f})")
    ratios = list(vls)
    metrics["pcc_mean"] = float(np.mean([metrics[f"x{r}/pcc_mean"] for r in ratios]))
    metrics["idw_pcc_mean"] = float(np.mean([metrics[f"x{r}/idw_pcc_mean"] for r in ratios]))
    metrics["gain_mean"] = metrics["pcc_mean"] - metrics["idw_pcc_mean"]
    return dict(sel=metrics["pcc_mean"], higher=True, metrics=metrics,
                text=f"pcc {metrics['pcc_mean']:.4f} (idw {metrics['idw_pcc_mean']:.4f}, gain {metrics['gain_mean']:+.4f}) ["
                     + "; ".join(parts) + "]")


def run_stad(a, dev):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = make_logger(a, "stad", bool(a.resume or a.resume_from))
    ck = load_last(a, out, "stad", log)
    if ck:
        for k in STAD_STRUCT:
            setattr(a, k, ck["args"][k])
        mae = build_mae(a)                                # weights come from last.pt together with the rest
    elif a.init:                                          # new run (fresh optimizer / schedule) from existing STAD weights
        ick = torch.load(a.init, map_location="cpu", weights_only=False)
        for k in STAD_STRUCT:
            setattr(a, k, ick["args"][k])
        seed_everything(a.seed)
        mae = build_mae(a)                                # the frozen MAE's weights are inside the STAD checkpoint
    else:
        if not a.mae:
            raise SystemExit("stad needs --mae <best.pt from the mae stage> (or --init / --resume)")
        seed_everything(a.seed)
        mck = torch.load(a.mae, map_location="cpu", weights_only=False)
        for k in MAE_STRUCT:
            setattr(a, k, mck["args"][k])
        mae = build_mae(a); mae.load_state_dict(mck["model"])
    model = JointSTAD(mae, a.patch, a.dim, a.stc_layers, a.den_layers, a.heads, harmonics=a.harmonics).to(dev)
    if a.init and not ck:
        model.load_state_dict(ick["model"])               # includes the latent scale
        log.info(f"initialised from {a.init} (epoch {ick.get('epoch')}); fresh optimizer and schedule")
    ds, tl = loaders(a, "train", a.ratios)
    vls = val_loaders(a, "val", a.ratios)
    if not ck and not a.init:
        if a.latent_scale == "auto":
            s = measure_scale(model, tl, dev); log.info(f"measured latent_scale = {s:.3f}")
        else:
            s = float(a.latent_scale)
        model.latent_scale.fill_(s); model._sync()
    mfe_fn = MFEProfileLoss(m=a.mfe_m, n=a.mfe_n, tau_max=a.mfe_tau_max, normalize_z=True,
                            r_fixed=a.mfe_r_fixed, distance="mse", reduction="mean").to(dev)

    def step(b, ep):
        w_mfe = mfe_weight(a, ep)
        miss = b["valid"].clone(); miss.scatter_(1, b["lr_idx"], 0.0)     # unobserved + recorded
        with autocast(dev):
            eps, pred, t = model(b, return_t=True)
            pred = pred.float()
            if a.aux_tmax < 1000:                         # signal-space losses only where x0 is a meaningful estimate
                keep = t < a.aux_tmax
                if bool(keep.any()):
                    sr_l = ((pred[keep] - b["sr"][keep]) ** 2 * b["valid"][keep][..., None]).mean()
                    pcc_l = pcc_loss(pred[keep], b["sr"][keep], miss[keep])
                else:
                    sr_l = pcc_l = pred.new_zeros(())
            else:
                sr_l = ((pred - b["sr"]) ** 2 * b["valid"][..., None]).mean()
                pcc_l = pcc_loss(pred, b["sr"], miss)
            mfe_l = pred.new_zeros(())
            if w_mfe > 0:                                 # entropy of the decoded estimate only means something at low noise
                low = t < a.mfe_tmax
                if bool(low.any()):
                    mfe_l = mfe_loss(mfe_fn, pred[low], b["sr"][low], b["valid"][low], a.mfe_channels)
            total = eps + a.sr_w * sr_l + a.pcc_w * pcc_l + w_mfe * mfe_l
        return dict(loss=total, eps=eps, sr=sr_l, pcc_loss=pcc_l, mfe=mfe_l, w_mfe=pred.new_tensor(w_mfe))

    fit(a, dev, log, "stad", out, model, model.trainable_parameters(), ds, tl, step,
        lambda: stad_validate(model, vls, dev, a), wd=0.01, ck=ck)
    log.close()


@torch.no_grad()
def mae_sr_predict(m, b):
    """The MAE used directly as a super-resolution model: encode ONLY the observed channels' tokens
    (b['lr_idx']), decode every channel.  Not what it was trained for (it saw 50% masks), so this is the
    'MAE alone' reference that Res-STAD has to beat."""
    sr, pos, lr_idx = b["sr"], b["pos"], b["lr_idx"]
    B, C, T = sr.shape
    K = lr_idx.shape[1]
    tok, N = m.patchify(sr)
    keep = (lr_idx[:, :, None] * N + torch.arange(N, device=sr.device)).reshape(B, K * N)
    hidden = torch.ones(B, C * N, device=sr.device).scatter_(1, keep, 0.0).nonzero()[:, 1].reshape(B, -1)
    restore = torch.cat([keep, hidden], 1).argsort(1)
    z = m._encode(tok, m._pos_tokens(pos, N, m.D, m.pos_enc), keep)
    out = m._decode(z, m._pos_tokens(pos, N, m.Dd, m.dec_pos), restore)
    return m.unpatchify(out, C)[..., :T]


@torch.no_grad()
def run_mae_eval(a, dev):
    """Evaluate a trained MAE checkpoint (`--ckpt .../mae/best.pt`) on --split (default: val).
    1. plain autoencoding with every token visible, scored on all recorded channels
    2. at each --ratios: the MAE used as a super-resolution model, the classical baselines, and 'ceiling'
       (IDW + decode(encode(true residual))): the best any diffusion model on this frozen MAE can reach."""
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    c = ck["args"]
    m = PosMAE(c["patch"], c["dim"], c["mae_depth"], c["heads"], latent_dim=c["latent_dim"])
    m.load_state_dict(ck["model"]); m.to(dev).eval()
    base = tuple(a.baselines)
    spline = SplineBaseline() if "spline" in base else None
    cap = a.max_eval_batches or 0
    res = {}

    def run(ratio, ceiling):
        _, dl = loaders(a, a.split, (ratio,), shuffle=False)
        names, cnt, acc = dl.dataset.datasets, {}, {}
        for bi, b in enumerate(dl):
            if a.eval_stride > 1 and bi % a.eval_stride:
                continue
            d = names[int(b["dataset_id"][0])]
            if cap and cnt.get(d, 0) >= cap:
                if all(cnt.get(x, 0) >= cap for x in names):
                    break
                continue
            cnt[d] = cnt.get(d, 0) + 1
            b = to_dev(b, dev)
            if ceiling:
                preds = {"model": m.decode_latent(m.encode_latent(b["sr"], b["pos"]), b["pos"], b["sr"].shape[-1])}
                w = b["valid"]
            else:
                preds, w = {"model": mae_sr_predict(m, b)}, None
                anchor = idw(b["lr"], b["lr_pos"], b["pos"])
                # Res-STAD's decoding ceiling: encode the TRUE residual (sr - IDW), decode it, add IDW back.
                # No diffusion model, however good, can exceed this through this frozen MAE.
                preds["ceiling"] = anchor + m.decode_latent(m.encode_latent(b["sr"] - anchor, b["pos"]), b["pos"],
                                                            b["sr"].shape[-1])
                if "idw" in base:
                    preds["idw"] = anchor
                if "nearest" in base:
                    preds["nearest"] = nearest_electrode(b["lr"], b["lr_pos"], b["pos"])
                if spline is not None:
                    preds["spline"] = spline(b)
            r = acc.setdefault(d, {})
            for name, pred in preds.items():
                sc = score(pred, b, w)
                r.setdefault(name, np.zeros(4)).__iadd__([sc[0].item(), sc[1].item(), sc[2].item(), sc[3].item()])
        out = {}
        for d, r in acc.items():
            e = dict(batches=cnt[d])
            for name, v in r.items():
                key = "" if name == "model" else f"{name}_"
                e[f"{key}pcc"], e[f"{key}nmse"] = v[0] / v[2], v[1] / v[2]
                e[f"{key}psnr"] = v[3] / v[2]
            bl = [k for k in r if k in ("idw", "nearest", "spline")]
            if bl:
                e["gain_vs_best_baseline"] = e["pcc"] - max(e[f"{k}_pcc"] for k in bl)
            out[d] = e
        return out

    with seeded(dev, a.val_seed):
        res["autoencoder_all_tokens_visible"] = run(a.ratios[0], True)
        for r in a.ratios:
            res[f"x{r}"] = run(r, False)
    print(f"\nMAE {a.ckpt}  (epoch {ck.get('epoch')}), split = {a.split}")
    print("\nautoencoder, every token visible (the ceiling STAD is bounded by), all recorded channels")
    print(f"  {'dataset':>12}  {'PCC':>7}  {'NMSE':>7}  {'PSNR(dB)':>8}")
    for d, e in res["autoencoder_all_tokens_visible"].items():
        print(f"  {d:>12}  {e['pcc']:7.4f}  {e['nmse']:7.4f}  {e['psnr']:8.2f}")
    print_eval_table({k: v for k, v in res.items() if k.startswith("x")})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"\nwrote {a.out}")


def run_eval(a, dev):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    c = ck["args"]
    mae = PosMAE(c["patch"], c["dim"], c["mae_depth"], c["heads"], latent_dim=c["latent_dim"])
    model = JointSTAD(mae, c["patch"], c["dim"], c["stc_layers"], c["den_layers"], c["heads"],
                      harmonics=c["harmonics"])
    model.load_state_dict(ck["model"]); model.to(dev)
    res = {}
    for r, dl in val_loaders(a, a.split, a.ratios).items():     # one loader per ratio (a deterministic pass uses ONE ratio)
        res[f"x{r}"] = evaluate(model, dl, dev, a, a.max_eval_batches, baselines=tuple(a.baselines), stride=a.eval_stride)
    print_eval_table(res)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"\nwrote {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["mae", "stad", "eval", "mae_eval"])
    p.add_argument("--pt_root", required=True)
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--mae"); p.add_argument("--ckpt")
    p.add_argument("--split", default=None, help="eval: test (default); mae_eval: val (default)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.5, help="dataset sampling ∝ n**alpha")
    p.add_argument("--ratios", type=int, nargs="+", default=[4, 8])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patch", type=int, default=32, help="samples per token: 32 at the 256 Hz of preprocessing/ = 125 ms")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8); p.add_argument("--mae_depth", type=int, default=6)
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--mask_ratio", type=float, default=0.5); p.add_argument("--channel_prob", type=float, default=0.5)
    p.add_argument("--stc_layers", type=int, default=4); p.add_argument("--den_layers", type=int, default=6)
    p.add_argument("--harmonics", choices=["graph", "sph"], default="graph")
    p.add_argument("--latent_scale", default="auto")
    p.add_argument("--sr_w", type=float, default=1.0, help="masked signal-space MSE weight")
    p.add_argument("--pcc_w", type=float, default=0.1, help="1-PCC on unobserved recorded channels")
    p.add_argument("--mfe_weight", type=float, default=0.05, help="final MFE weight; ramped in by --mfe_start / --mfe_ramp (epochs)")
    p.add_argument("--aux_tmax", type=int, default=1000, help="signal-space (sr, pcc) losses only on samples with diffusion step t < this; 1000 = all. At high noise their gradient is up to ~30x the noise loss's (measured) and dominates the clipped update")
    p.add_argument("--mfe_tmax", type=int, default=1000, help="MFE only on samples with diffusion step t < this (of 1000); 1000 = all")
    p.add_argument("--init", default=None, help="stad: start a NEW run (fresh optimizer and schedule) from this STAD best.pt / snapshot")
    p.add_argument("--mfe_start", type=int, default=20); p.add_argument("--mfe_ramp", type=int, default=30)
    p.add_argument("--mfe_channels", type=int, default=16, help="random channel subset per step; 0 = all")
    p.add_argument("--mfe_m", type=int, default=2); p.add_argument("--mfe_n", type=float, default=2.0)
    p.add_argument("--mfe_tau_max", type=int, default=5); p.add_argument("--mfe_r_fixed", type=float, default=0.15)
    p.add_argument("--steps", type=int, default=50); p.add_argument("--oneshot_t", type=int, default=None)
    p.add_argument("--n_samples", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=0, help="smoke tests: batches per epoch")
    p.add_argument("--max_eval_batches", type=int, default=0, help="batches PER DATASET in `eval` (0 = all)")
    p.add_argument("--eval_stride", type=int, default=1, help="`eval`/`mae_eval`: score only every Nth batch (spans all subjects; 5 = a fifth of the data)")
    p.add_argument("--baselines", nargs="+", default=["nearest", "idw", "spline"], choices=["nearest", "idw", "spline"],
                   help="classical baselines scored next to the model in `eval` (training validation always uses idw only)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g = p.add_argument_group("schedule, validation, logging, resume")
    g.add_argument("--sched", choices=["cosine", "const"], default="cosine")
    g.add_argument("--warmup_steps", type=int, default=500)
    g.add_argument("--min_lr_ratio", type=float, default=0.1, help="cosine floor as a fraction of --lr")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--ema", type=float, default=None, help="EMA decay of the weights used for validation/best.pt/eval (stad default 0.999, mae off)")
    g.add_argument("--spike_factor", type=float, default=None, help="skip a step whose grad norm exceeds this x the recent median (stad default 10, mae off)")
    g.add_argument("--snapshot_steps", type=int, default=None, help="write a rolling model snapshot every N steps (stad default 5000, mae off)")
    g.add_argument("--keep_snapshots", type=int, default=4)
    g.add_argument("--diverge_warmup", type=int, default=300, help="steps before the divergence monitor starts judging")
    g.add_argument("--diverge_ratio", type=float, default=None, help="stop if the loss stays above this x the median healthy loss, or the grad norm 6x its median (stad default 2.0, mae off)")
    g.add_argument("--val_steps", type=int, default=10, help="DDIM steps for STAD validation during training (eval uses --steps)")
    g.add_argument("--val_seed", type=int, default=1234, help="fixed masks / sampling noise for validation")
    g.add_argument("--val_batches", type=int, default=None,
                   help="validation batches PER DATASET during training (default: all for mae, 25 for stad)")
    g.add_argument("--log_every", type=int, default=50, help="steps between train-metric records")
    g.add_argument("--ckpt_steps", type=int, default=1000, help="also write last.pt every N steps (0 = epoch ends only)")
    g.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    g.add_argument("--resume_from", default=None, help="continue from this last.pt")
    g.add_argument("--stop_after_steps", type=int, default=0, help="save last.pt and exit at this global step (tests, preemption drills)")
    g.add_argument("--wandb", default="", help="wandb project name; empty = off")
    g.add_argument("--run_name", default=None)
    a = p.parse_args()
    if a.stage in ("mae", "stad") and not a.out:
        p.error(f"{a.stage} needs --out")
    if a.stage == "mae" and a.val_batches is None:
        a.val_batches = 0
    if a.split is None:
        a.split = "val" if a.stage == "mae_eval" else "test"
    stad = a.stage == "stad"                                  # run-safety defaults: on for STAD, off for the MAE
    a.ema = (0.999 if stad else 0.0) if a.ema is None else a.ema
    a.spike_factor = (10.0 if stad else 0.0) if a.spike_factor is None else a.spike_factor
    a.snapshot_steps = (5000 if stad else 0) if a.snapshot_steps is None else a.snapshot_steps
    a.diverge_ratio = (2.0 if stad else 0.0) if a.diverge_ratio is None else a.diverge_ratio
    dev = torch.device(a.device)
    {"mae": run_mae, "stad": run_stad, "eval": run_eval, "mae_eval": run_mae_eval}[a.stage](a, dev)


if __name__ == "__main__":
    main()
