"""Write a second copy of a prepared NPZ that uses the WITHIN-SUBJECT protocol.

    python local_test/data_prep/add_window_split.py --npz outputs/deap/deap_prc1.npz \
        --out outputs/deap/deap_prc1_within.npz

The published EEG super-resolution papers state an "80/20 split" without saying
whether subjects are held out.  Our runs held subjects out (cross-subject),
which is the harder protocol and scores much lower for any TRAINED method;
interpolation is unaffected because it never trains.  To compare like with
like, this produces the same data with a within-subject split: 80/10/10 of each
subject's TRIALS (grouped, so no trial straddles the split), every subject
present in all three parts.

Nothing else changes: same windows, same preprocessing, same electrodes.
Report both protocols side by side.
"""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "res_stad"))
from dataset.npz_sr_data import make_window_split

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=2024)
a = p.parse_args()

z = np.load(a.npz, allow_pickle=False)
sid = z["subject_ids"].astype(str)
tid = z["trial_ids"] if "trial_ids" in z.files else (
      z["run_ids"] if "run_ids" in z.files else None)
idx = make_window_split(sid, tid, seed=a.seed)

payload = {k: z[k] for k in z.files if not k.startswith("split_")}
payload.update({f"split_idx_{k}": v for k, v in idx.items()})
# keep subject lists too, so the file still reports which subjects exist
for k in ("train", "val", "test"):
    payload[f"split_{k}"] = np.unique(sid[idx[k]])
np.savez(a.out, **payload)

print(f"{a.npz} -> {a.out}  (within-subject)")
for k in ("train", "val", "test"):
    print(f"  {k:5s}: {len(idx[k]):6d} windows, {len(np.unique(sid[idx[k]]))} subjects")
ov = set(map(tuple, np.c_[sid[idx['train']], tid[idx['train']]] if tid is not None else [])) & \
     set(map(tuple, np.c_[sid[idx['test']], tid[idx['test']]] if tid is not None else []))
print(f"  trials shared between train and test: {len(ov)} (must be 0)")
