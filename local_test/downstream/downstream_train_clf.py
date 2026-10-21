"""Downstream emotion classification with a classifier we train ourselves.

    python local_test/downstream/downstream_train_clf.py \
        --npz outputs/deap_raw/deap_raw_prc1.npz \
        --recon outputs/deap_raw/results/recon_stad_resspline_lr16.npz --label valence

The pretrained RBTransformer weights in codes/interpolation_deap score kappa ~0
even on the real 32-channel data, i.e. they guess, so they cannot judge a
reconstruction.  This trains a small classifier on the REAL 32-channel signal of
the TRAIN subjects, checks it beats chance on real held-out data, and only then
applies it, unchanged, to every reconstruction.

Features: log band power per channel in 5 EEG bands (the standard DEAP feature),
z-scored with statistics from the training set.  Classifier: logistic regression.
Simple on purpose -- the point is to measure the reconstructions, not to win an
emotion-recognition benchmark, and a simple model is less likely to key on
artefacts that reconstruction happens to preserve.

Reported per window and per trial (mean probability over the trial's windows),
as accuracy, Cohen's kappa and macro F1.  Kappa is the one that matters: it is 0
for a classifier that only predicts the majority class.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "res_stad"))
from dataset import npz_sr_data as nz

BANDS = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
LABEL_COL = {"valence": 0, "arousal": 1, "dominance": 2, "liking": 3}

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True, help="prepared dataset (for training the classifier)")
p.add_argument("--recon", required=True, help="recon_*.npz to evaluate")
p.add_argument("--label", default="valence", choices=sorted(LABEL_COL))
p.add_argument("--subject_dependent", action="store_true",
               help="train the classifier on OTHER TRIALS of the same subjects "
                    "(what SRGDiff calls subject-dependent, and the standard DEAP "
                    "protocol). Cross-subject emotion decoding from band power is "
                    "near chance, so it cannot rank reconstructions.")
p.add_argument("--test_frac", type=float, default=0.3, help="trials per subject held out")
p.add_argument("--train_on", default="all", choices=["all", "recon_subjects"],
               help="'all': train the classifier on every subject's real trials "
                    "except the held-out test trials (still subject-dependent for "
                    "the test subjects, just far more training data). "
                    "'recon_subjects': only the 5 test subjects' other trials.")
p.add_argument("--window_level", action="store_true",
               help="score each 4 s window separately. Default is trial level: the "
                    "features of a trial's windows are averaged first, which is how "
                    "DEAP emotion results are normally reported and far less noisy "
                    "(one label per trial, not per 4 s).")
p.add_argument("--out_json", default="")
a = p.parse_args()

from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def feats(X, fs):
    """(N, C, T) -> (N, C*len(BANDS)) log band power."""
    f, P = welch(X, fs=fs, nperseg=min(X.shape[-1], 256), axis=-1)
    cols = [np.log(P[..., (f >= lo) & (f < hi)].mean(-1) + 1e-12) for lo, hi in BANDS]
    return np.concatenate(cols, axis=1)


meta = nz.load_meta(a.npz)
fs = meta["fs"]
z = np.load(a.npz, allow_pickle=False)
lab_all = z["labels"][:, LABEL_COL[a.label]]
y_all = (lab_all >= 5).astype(int)

r_probe = np.load(a.recon, allow_pickle=False)
if a.subject_dependent:
    # Trials of the recon's own subjects: a random test_frac of each subject's
    # trials becomes the evaluation set, the rest trains the classifier on REAL
    # data.  Splitting by TRIAL (not window) keeps neighbouring windows of one
    # trial on the same side.
    sid_all = z["subject_ids"].astype(str)
    tid_all = z["trial_ids"] if "trial_ids" in z.files else np.zeros(len(sid_all), int)
    subs = set(r_probe["subject_ids"].astype(str).tolist())
    rng = np.random.default_rng(2024)
    test_keys = set()
    for sname in sorted(subs):
        t = np.unique(tid_all[sid_all == sname])
        pick = rng.choice(t, size=max(1, int(round(a.test_frac * len(t)))), replace=False)
        test_keys |= {f"{sname}_{x}" for x in pick}
    keys_all = np.array([f"{a_}_{b_}" for a_, b_ in zip(sid_all, tid_all)])
    in_subs = (np.ones(len(sid_all), bool) if a.train_on == "all"
               else np.isin(sid_all, list(subs)))
    train_keys = np.array(sorted(set(keys_all[in_subs]) - test_keys))
    rng.shuffle(train_keys)
    n_va = max(1, int(round(0.15 * len(train_keys))))
    va_keys, tr_keys = set(train_keys[:n_va]), set(train_keys[n_va:])
    tr = np.where(in_subs & np.isin(keys_all, list(tr_keys)))[0]
    va = np.where(in_subs & np.isin(keys_all, list(va_keys)))[0]   # unseen TRIALS
    EVAL_KEYS = test_keys
else:
    tr = nz.split_indices(a.npz, "train")
    va = nz.split_indices(a.npz, "val")
    EVAL_KEYS = None

def agg(F, keys, y=None):
    """Average each trial's window features; returns (F, keys, y) per trial."""
    if a.window_level:
        return (F, keys, y)
    uk = np.unique(keys)
    Fa = np.stack([F[keys == k].mean(0) for k in uk])
    ya = None if y is None else np.array([y[keys == k][0] for k in uk])
    return Fa, uk, ya

keys_z = np.array([f"{x}_{t}" for x, t in zip(z["subject_ids"].astype(str),
                   z["trial_ids"] if "trial_ids" in z.files else np.zeros(len(z["SR"]), int))])
Xtr, ktr, ytr = agg(feats(z["SR"][tr].astype(np.float64), fs), keys_z[tr], y_all[tr])
Xva, kva, yva = agg(feats(z["SR"][va].astype(np.float64), fs), keys_z[va], y_all[va])
mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8
clf = LogisticRegression(max_iter=2000, C=0.1)
clf.fit((Xtr - mu) / sd, ytr)

sanity = dict(
    train_windows=int(len(tr)), val_windows=int(len(va)),
    val_acc=float(accuracy_score(yva, clf.predict((Xva - mu) / sd))),
    val_kappa=float(cohen_kappa_score(yva, clf.predict((Xva - mu) / sd))),
    val_majority=float(max(yva.mean(), 1 - yva.mean())))
unit = "windows" if a.window_level else "trials"
print(f"classifier trained on {sanity['train_windows']} real 32ch {unit} "
      f"({a.label}, >=5 is high)")
print(f"  real UNSEEN-TRIAL data: acc {sanity['val_acc']:.4f}, kappa {sanity['val_kappa']:.4f} "
      f"(majority class would give acc {sanity['val_majority']:.4f}, kappa 0)")
if sanity["val_kappa"] < 0.02:
    print("  WARNING: the classifier barely beats chance on REAL data, so it cannot "
          "judge reconstructions either. Treat the table below as uninformative.")

# ---- evaluate every reconstruction in the file -----------------------------
r = r_probe
y = (r["labels"][:, LABEL_COL[a.label]] >= 5).astype(int)
trial = r["trial_ids"] if "trial_ids" in r.files else np.arange(len(y))
key = np.array([f"{s}_{t}" for s, t in zip(r["subject_ids"].astype(str), trial)])
sel = np.ones(len(y), bool) if EVAL_KEYS is None else np.isin(key, list(EVAL_KEYS))
y, key = y[sel], key[sel]
print(f"protocol: {'subject-dependent' if a.subject_dependent else 'cross-subject'}; "
      f"scoring {int(sel.sum())} windows over {len(np.unique(key))} held-out trials")

signals = {"ground truth (32ch)": r["ground_truth"][sel],
           f"observed only ({len(r['lr_idx'])}ch, rest zero)": r["observed_only"][sel]}
for i, m in enumerate(r["methods"]):
    signals[str(m)] = r[f"pred_{i}"][sel]

rows = []
for name, X in signals.items():
    Fw = feats(np.asarray(X, np.float64), fs)
    Fa, ka, ya = agg(Fw, key, y)
    pr = clf.predict_proba((Fa - mu) / sd)[:, 1]
    pred = (pr >= 0.5).astype(int)
    # per-trial column: identical to the main one at trial level, and a
    # majority vote over the trial's windows at window level
    uk = np.unique(key)
    tp = np.array([(clf.predict_proba((agg(Fw[key == k], key[key == k])[0] - mu) / sd)[:, 1].mean()
                    >= 0.5).astype(int) for k in uk]) if a.window_level else pred
    ty = np.array([y[key == k][0] for k in uk]) if a.window_level else ya
    rows.append((name, accuracy_score(ya, pred), cohen_kappa_score(ya, pred),
                 f1_score(ya, pred, average="macro"),
                 accuracy_score(ty, tp), cohen_kappa_score(ty, tp)))

hdr = (f"{'input to classifier':>44} {'acc':>7} {'kappa':>7} {'macroF1':>8} "
       f"{'acc(trial)':>11} {'kappa(trial)':>13}")
print("\n" + hdr); print("-" * len(hdr))
for r_ in rows:
    print(f"{r_[0]:>44} {r_[1]:7.4f} {r_[2]:7.4f} {r_[3]:8.4f} {r_[4]:11.4f} {r_[5]:13.4f}")
print("-" * len(hdr))
print("ground truth = upper limit, observed only = lower limit; a reconstruction is "
      "useful when it sits clearly above 'observed only'.")
if a.out_json:
    Path(a.out_json).write_text(json.dumps(dict(
        label=a.label, recon=a.recon, sanity=sanity,
        rows=[dict(zip(["input", "acc", "kappa", "macro_f1", "acc_trial", "kappa_trial"], x))
              for x in rows]), indent=2))
