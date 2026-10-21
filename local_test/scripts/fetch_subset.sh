#!/usr/bin/env bash
# Fetch a MINIMAL SEED-IV subset for local correctness testing.
#
# Truncation happens ON THE SERVER before transfer, so you copy ~30 MB instead
# of 286 MB per file.  Trials are kept whole (each is a full ~120 s clip), so
# verify_sample_rate still validates properly -- only the trial COUNT is cut.
#
#   ./fetch_subset.sh user@172.18.40.xx            # 2 subjects x 3 trials
#   ./fetch_subset.sh user@172.18.40.xx 3 6        # 3 subjects x 6 trials
#   ./fetch_subset.sh user@172.18.40.xx 1 24       # 1 full subject-session
set -euo pipefail

REMOTE="${1:?usage: ./fetch_subset.sh user@host [n_subjects] [n_trials]}"
N_SUBJ="${2:-2}"
N_TRIALS="${3:-3}"

REMOTE_RAW="/DATA/EEG-MTP/seed4/eeg_raw_data"
REMOTE_TMP="/tmp/seed4_subset_$$"
LOCAL_RAW="$(cd "$(dirname "$0")/.." && pwd)/data/seed4/eeg_raw_data/1"

mkdir -p "$LOCAL_RAW"

echo "Truncating $N_SUBJ file(s) to $N_TRIALS trial(s) on the server..."
ssh "$REMOTE" "N_SUBJ=$N_SUBJ N_TRIALS=$N_TRIALS SRC=$REMOTE_RAW DST=$REMOTE_TMP python3 -" <<'PYEOF'
import os, re, glob
import numpy as np
from scipy.io import loadmat, savemat

src, dst = os.environ["SRC"], os.environ["DST"]
n_subj, n_trials = int(os.environ["N_SUBJ"]), int(os.environ["N_TRIALS"])
os.makedirs(dst, exist_ok=True)

files = sorted(glob.glob(os.path.join(src, "1", "*.mat")))[:n_subj]
if not files:
    raise SystemExit(f"No .mat files under {src}/1")

pat = re.compile(r"^(?P<p>.+?)_?eeg(?P<i>\d+)$", re.I)
for path in files:
    mat = loadmat(path)
    keyed = sorted(
        ((int(m.group("i")), k) for k in mat
         if not k.startswith("__") and (m := pat.match(k))),
    )[:n_trials]
    out = {}
    for _, k in keyed:
        a = np.asarray(mat[k])
        out[k] = a if a.shape[0] == 62 else a.T
    name = os.path.basename(path)
    savemat(os.path.join(dst, name), out, do_compression=True)
    mb = os.path.getsize(os.path.join(dst, name)) / 1e6
    shape = next(iter(out.values())).shape
    print(f"  {name}: {len(out)} trials, {shape} -> {mb:.0f} MB")
PYEOF

echo
echo "Transferring..."
rsync -h --progress "$REMOTE:$REMOTE_TMP/*.mat" "$LOCAL_RAW/"
ssh "$REMOTE" "rm -rf $REMOTE_TMP"

echo
du -sh "$(dirname "$(dirname "$LOCAL_RAW")")"
echo
echo "Next:  python3 local_test/diagnostics/check_rate.py"
echo "Note:  FinalPrC-1 warns that the trial count != 24 labels. That is"
echo "       expected for a subset and is not an error."
