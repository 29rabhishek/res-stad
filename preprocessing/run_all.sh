#!/usr/bin/env bash
# Convert every dataset to the shared 256 Hz PrC-1 .pt tree, then verify it.
#
#   OUT=/path/to/joint_pt_256hz WORKERS=48 bash preprocessing/run_all.sh
#
# Datasets run one after another (they share one manifest); each uses WORKERS processes.
# Re-running skips recordings that already exist; add OVERWRITE=1 to redo them all.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/storage/ab_abhishek/conda/envs/srgdiff/bin/python}"
OUT="${OUT:-/bhallukah/s24013/Datasets_ihub_project/joint_pt_256hz}"
WORKERS="${WORKERS:-48}"
EXTRA=()
[[ -z "${OVERWRITE:-}" ]] || EXTRA+=(--overwrite)

mkdir -p "$OUT"
status=0
for d in physionet deap seed4 things_eeg2 srm; do        # srm = held-out test dataset, last
  echo "=================== $d  ($(date '+%F %T'))"
  "$PY" -I "$ROOT/preprocessing/datasets/${d}_to_pt.py" --out "$OUT" --workers "$WORKERS" "${EXTRA[@]}" || { echo "!! $d FAILED"; status=1; }
done
echo "=================== verify  ($(date '+%F %T'))"
"$PY" -I "$ROOT/preprocessing/verify_pt_tree.py" --root "$OUT" --per_dataset 0 || status=1
echo "=================== finished with status $status  ($(date '+%F %T'))"
exit $status
