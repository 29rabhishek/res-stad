#!/usr/bin/env bash
# End-to-end correctness smoke test at tiny scale.
#
# Metrics are meaningless -- the point is that every stage completes, the
# shapes agree, and all eight fixes are active.  Real training goes on the
# IIT server; see README.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"
# Use the real dataset when SEED4_BASE_DIR points at one; otherwise fall back
# to the synthetic files under local_test/data.
DATA="${SEED4_BASE_DIR:-$ROOT/local_test/data/seed4}"
export PYTHONPATH="$ROOT/res_stad:${PYTHONPATH:-}"

if [ ! -d "$DATA/eeg_raw_data" ]; then
  echo "No eeg_raw_data/ under: $DATA"
  echo
  echo "Point SEED4_BASE_DIR at the dataset root, e.g."
  echo "    SEED4_BASE_DIR=/DATA/EEG-MTP/seed4 ./local_test/scripts/run_smoke.sh"
  echo
  echo "Or work with a local copy -- fetch a subset from the server:"
  echo "    ./local_test/scripts/fetch_subset.sh user@172.18.40.xx"
  echo "or generate synthetic files:"
  echo "    python3 local_test/data_prep/make_fake_seed4.py --subjects 2 --trials 3 --seconds 120"
  exit 1
fi

echo "=== 1/4  sample rate ==="
SEED4_BASE_DIR="$DATA" python3 local_test/diagnostics/check_rate.py | tail -12

echo
echo "=== 2/4  PrC-1 preprocessing (the real script) ==="
# Never delete a real cache: only clear the synthetic one under local_test.
case "$DATA" in
  */local_test/data/seed4) rm -rf "$DATA/eeg_processed_data" ;;
  *) echo "  (real dataset -- writing to $DATA/eeg_processed_data,"
     echo "   existing contents are NOT deleted by this script)" ;;
esac
( cd preprocessing/seed4 && SEED4_BASE_DIR="$DATA" python3 FinalPrC-1.py ) 2>&1 \
  | grep -E "Session stats|Total windows|Saved PrC-1 output|Successfully processed|Failed" \
  | sed 's/^/  /'

echo
echo "=== 3/4  output shapes ==="
SEED4_DATA="$DATA" python3 - <<'PY'
import glob, json, os
import numpy as np
root = os.environ["SEED4_DATA"]
dirs = sorted(glob.glob(f"{root}/eeg_processed_data/*/*"))[:3]
if not dirs:
    raise SystemExit("  no processed output found")
for d in dirs:
    X = np.load(f"{d}/X_prc1.npy")
    stats = np.load(f"{d}/X_prc1_norm_stats.npy")
    meta = json.load(open(f"{d}/prc1_meta.json"))
    scope = "session" if np.allclose(stats[:, 1], stats[0, 1]) else "per-window"
    print(f"  {d.split('/')[-1]}: X={X.shape}  fs={meta['target_fs']}Hz  "
          f"norm scope={scope}  range=[{X.min():.2f}, {X.max():.2f}]")
    assert X.shape[2] == 800, f"expected 800 samples, got {X.shape[2]}"
PY

echo
echo "=== 4/4  model shapes + all eight fixes ==="
python3 local_test/verification/verify_fixes.py

echo
echo "Pipeline is wired correctly. Run real training on the IIT server."
