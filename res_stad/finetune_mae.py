"""Fine-tune a trained MAE so that its decoder also reconstructs VISIBLE tokens.

Why: the MAE of `train_joint.py mae` is graded only on the tokens it could not see.  STAD uses it the other way
round: it encodes a fully visible signal (the true residual), diffuses in that latent space and decodes the result.
The decoder was never trained for that, so decode(encode(x)) has the right shape but the wrong amplitude (validation
NMSE about 1.1, worse than predicting zero), which caps what any denoiser on top of it can reach.

What: continue from the MAE checkpoint with
    loss = L_masked + visible_weight * L_visible
and, in a fraction `full_visible_prob` of the batches, hide nothing at all (the exact STAD regime).  The masked loss
stays, so the model keeps the masked-filling ability that already beats the classical baselines.

    python res_stad/finetune_mae.py --pt_root $PT --init runs/mae/best.pt --out runs/mae_ft --epochs 12

Output (--out): best.pt in the same format as the original MAE (usable as `train_joint.py stad --mae`), last.pt, train.log,
metrics.jsonl.  best.pt is chosen on  masked_loss/zero_ref + round-trip NMSE  (lower is better).
Check the result with:  train_joint.py mae_eval --ckpt runs/mae_ft/best.pt   (the 'ceiling' row should rise, NMSE fall).
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors.idw_pos import idw
from train_joint import (MAE_STRUCT, autocast, build_mae, fit, load_last, loaders, make_logger, mae_validate, score,
                         seed_everything, to_dev, val_loaders)


def roundtrip_validate(m, dl, dev, a):
    """Masked-token metrics (as in the MAE stage) + how well decode(encode(x)) reproduces x with EVERY token visible,
    on all recorded channels, and the Res-STAD decoding ceiling (IDW + decode(encode(true residual)))."""
    base = mae_validate(m, dl, dev, a)
    m.eval()
    names, cnt, acc = dl.dataset.datasets, {}, {}
    cap = a.val_batches or 0
    with torch.no_grad():
        for b in dl:
            d = names[int(b["dataset_id"][0])]
            if cap and cnt.get(d, 0) >= cap:
                if all(cnt.get(x, 0) >= cap for x in names):
                    break
                continue
            cnt[d] = cnt.get(d, 0) + 1
            b = to_dev(b, dev)
            T = b["sr"].shape[-1]
            rt = m.decode_latent(m.encode_latent(b["sr"], b["pos"]), b["pos"], T)
            anchor = idw(b["lr"], b["lr_pos"], b["pos"])
            ceil = anchor + m.decode_latent(m.encode_latent(b["sr"] - anchor, b["pos"]), b["pos"], T)
            r = acc.setdefault(d, np.zeros(8))
            s1, s2 = score(rt, b, b["valid"]), score(ceil, b)
            r += [s1[0].item(), s1[1].item(), s1[2].item(), s1[3].item(), s2[0].item(), s2[1].item(), s2[2].item(), s2[3].item()]
    met = dict(base["metrics"])
    for d, r in acc.items():
        met[f"roundtrip_pcc/{d}"], met[f"roundtrip_nmse/{d}"], met[f"roundtrip_psnr/{d}"] = r[0] / r[2], r[1] / r[2], r[3] / r[2]
        met[f"ceiling_pcc/{d}"], met[f"ceiling_nmse/{d}"] = r[4] / r[6], r[5] / r[6]
    for k in ("roundtrip_pcc", "roundtrip_nmse", "roundtrip_psnr", "ceiling_pcc", "ceiling_nmse"):
        met[f"{k}_mean"] = float(np.mean([met[f"{k}/{d}"] for d in acc]))
    sel = met["loss_mean"] / met["zero_ref_mean"] + met["roundtrip_nmse_mean"]
    text = (f"masked {met['loss_mean']:.4f} ({100 * met['loss_mean'] / met['zero_ref_mean']:.1f}% of zero-pred) | "
            f"all-visible round trip: PCC {met['roundtrip_pcc_mean']:.3f} NMSE {met['roundtrip_nmse_mean']:.3f} "
            f"PSNR {met['roundtrip_psnr_mean']:.1f} dB | STAD ceiling @x4: PCC {met['ceiling_pcc_mean']:.3f} NMSE {met['ceiling_nmse_mean']:.3f}")
    return dict(sel=sel, higher=False, metrics=met, text=text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pt_root", required=True)
    p.add_argument("--init", required=True, help="MAE best.pt from `train_joint.py mae` to start from")
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_steps", type=int, default=0, help="steps per epoch (0 = a full pass over the training set)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--alpha", type=float, default=0.5, help="dataset sampling ~ n**alpha")
    p.add_argument("--visible_weight", type=float, default=1.0, help="weight of the visible-token loss")
    p.add_argument("--full_visible_prob", type=float, default=0.25, help="share of batches with nothing masked")
    p.add_argument("--mask_ratio", type=float, default=0.5)
    p.add_argument("--channel_prob", type=float, default=0.5)
    p.add_argument("--val_batches", type=int, default=0, help="validation batches per dataset (0 = all)")
    p.add_argument("--val_seed", type=int, default=1234)
    p.add_argument("--sched", choices=["cosine", "const"], default="cosine")
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--ckpt_steps", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume_from", default=None)
    p.add_argument("--stop_after_steps", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wandb", default="")
    p.add_argument("--run_name", default=None)
    a = p.parse_args()
    a.ema = a.spike_factor = a.snapshot_steps = a.diverge_ratio = 0           # not needed for this short stage
    dev = torch.device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = make_logger(a, "mae_ft", bool(a.resume or a.resume_from))
    ck = load_last(a, out, "mae_ft", log)
    src = ck if ck else torch.load(a.init, map_location="cpu", weights_only=False)
    for k in MAE_STRUCT:
        setattr(a, k, src["args"][k])
    if not ck:
        seed_everything(a.seed)
    m = build_mae(a).to(dev)
    if not ck:                                    # a resumed run gets its weights from last.pt inside fit()
        m.load_state_dict(src["model"])
        log.info(f"initialised from {a.init} (epoch {src.get('epoch')})")
    ds, tl = loaders(a, "train", (1,))
    vl = val_loaders(a, "val", [4])[4]            # ratio 4: also gives lr / lr_pos for the decoding-ceiling check

    def step(b, ep):
        full = random.random() < a.full_visible_prob
        with autocast(dev):
            loss_m, pred, mask = m(b["sr"], b["pos"], 0.0 if full else a.mask_ratio, a.channel_prob)
        tok, _ = m.patchify(b["sr"])
        vis = 1.0 - mask
        loss_v = (((pred.float() - tok) ** 2).mean(-1) * vis).sum() / vis.sum().clamp_min(1)
        loss_m = loss_m.float()
        return dict(loss=loss_m + a.visible_weight * loss_v, masked=loss_m, visible=loss_v,
                    full=torch.tensor(float(full), device=dev))

    fit(a, dev, log, "mae_ft", out, m, list(m.parameters()), ds, tl, step, lambda: roundtrip_validate(m, vl, dev, a),
        wd=0.05, ck=ck)
    log.close()


if __name__ == "__main__":
    main()
