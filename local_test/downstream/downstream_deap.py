"""Downstream emotion classification on DEAP reconstructions.

    python local_test/downstream/downstream_deap.py --recon outputs/deap/results/recon_lr16.npz \
        --recon_stad outputs/deap/results/recon_stad_lr16.npz --label arousal

Judges each reconstruction by whether an emotion classifier still works on it,
not by waveform similarity.  The classifier is the pretrained RBTransformer in
codes/interpolation_deap (binary valence / arousal / dominance), used unchanged
for every method, so the comparison between methods is fair.

Rows: ground truth 32ch (upper limit), observed channels only (lower limit),
then every reconstruction in the file.  Reported per 1 s segment and per trial
(majority vote over that trial's segments).

CAVEAT: the pretrained weights come from Hugging Face and their train/test
split is unknown, so they may have seen these test subjects.  Absolute accuracy
may be optimistic; the ranking across methods is still meaningful.
"""
import sys, argparse, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CLS_DIR = ROOT / "codes" / "interpolation_deap"
sys.path.insert(0, str(CLS_DIR))

LABEL_COL = {"valence": 0, "arousal": 1, "dominance": 2, "liking": 3}   # DEAP label order
WEIGHTS = {"arousal": "deap-binary-arousal-Kfold-1",
           "dominance": "deap-binary-dominance-Kfold-2",
           "valence": "deap-binary-valence-Kfold-3"}

p = argparse.ArgumentParser()
p.add_argument("--recon", required=True, help="recon_lrN.npz (interpolation methods)")
p.add_argument("--recon_stad", default="", help="recon_stad_lrN.npz, merged in if given")
p.add_argument("--label", default="arousal", choices=sorted(LABEL_COL))
p.add_argument("--seg", type=int, default=128, help="classifier segment length (1 s at 128 Hz)")
p.add_argument("--batch", type=int, default=256)
p.add_argument("--out_json", default="")
a = p.parse_args()

from model import RBTransformer
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

dev = "cuda" if torch.cuda.is_available() else "cpu"
z = np.load(a.recon, allow_pickle=False)
lr_idx = z["lr_idx"]
labels = z["labels"][:, LABEL_COL[a.label]]
y = (labels >= 5).astype(int)                      # DEAP's usual binary split
trial = z["trial_ids"] if "trial_ids" in z.files else np.arange(len(y))
subj = z["subject_ids"].astype(str)
trial_key = np.array([f"{s}_{t}" for s, t in zip(subj, trial)])

signals = {"ground truth (32ch)": z["ground_truth"],
           f"observed only ({len(lr_idx)}ch, rest zero)": z["observed_only"]}
for i, m in enumerate(z["methods"]):
    signals[str(m)] = z[f"pred_{i}"]
if a.recon_stad:
    zs = np.load(a.recon_stad, allow_pickle=False)
    assert len(zs["ground_truth"]) == len(z["ground_truth"]), "the two files cover different windows"
    for i, m in enumerate(zs["methods"]):
        if str(m).startswith("STAD") or "alpha from val" in str(m):
            signals[str(m)] = zs[f"pred_{i}"]

print(f"label={a.label} (>=5 is high)  windows={len(y)}  positives={y.mean():.1%}  "
      f"observed={len(lr_idx)}ch  methods={len(signals)}")

# --- classifier ------------------------------------------------------------
wdir = CLS_DIR / WEIGHTS[a.label]
cfg = json.loads((wdir / "config.json").read_text())
model = RBTransformer(**cfg).to(dev)
model.load_state_dict(load_file(str(wdir / "model.safetensors"), device=str(dev)))
model.eval()
print(f"classifier: {wdir.name}  {cfg}")


def bde(seg):
    """The 4 features inference.py feeds the model: mean, std, max, min per electrode."""
    return np.stack([seg.mean(-1), seg.std(-1), seg.max(-1), seg.min(-1)], axis=-1)


def predict(X):
    """X (N, 32, T) -> per-segment predictions and the segment's window index."""
    N, C, T = X.shape
    n_seg = T // a.seg
    segs = X[:, :, :n_seg * a.seg].reshape(N, C, n_seg, a.seg).transpose(0, 2, 1, 3)
    segs = segs.reshape(N * n_seg, C, a.seg).astype(np.float32)
    feats = torch.tensor(bde(segs), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(feats), a.batch):
            out.append(model(feats[i:i + a.batch].to(dev)).argmax(1).cpu().numpy())
    return np.concatenate(out), np.repeat(np.arange(N), n_seg)


rows = []
for name, X in signals.items():
    pred, win_of_seg = predict(np.asarray(X, dtype=np.float32))
    y_seg = y[win_of_seg]
    acc = accuracy_score(y_seg, pred)
    kap = cohen_kappa_score(y_seg, pred)
    f1 = f1_score(y_seg, pred, average="macro")
    # per trial: majority vote over all segments of that trial
    keys = trial_key[win_of_seg]
    uk = np.unique(keys)
    tp = np.array([np.bincount(pred[keys == k], minlength=2).argmax() for k in uk])
    ty = np.array([y[trial_key == k][0] for k in uk])
    rows.append((name, acc, kap, f1, accuracy_score(ty, tp), cohen_kappa_score(ty, tp)))
    print(f"  done: {name}")

hdr = f"{'input to classifier':>52} {'acc':>7} {'kappa':>7} {'macroF1':>8} {'acc(trial)':>11} {'kappa(trial)':>13}"
print("\n" + hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r[0]:>52} {r[1]:7.4f} {r[2]:7.4f} {r[3]:8.4f} {r[4]:11.4f} {r[5]:13.4f}")
print("-" * len(hdr))
print("ground truth = upper limit, observed only = lower limit; a method is useful "
      "when it sits clearly above 'observed only'.")
if a.out_json:
    Path(a.out_json).write_text(json.dumps(
        dict(label=a.label, recon=a.recon, windows=int(len(y)),
             rows=[dict(zip(["input", "acc", "kappa", "macro_f1", "acc_trial", "kappa_trial"], r))
                   for r in rows]), indent=2))
