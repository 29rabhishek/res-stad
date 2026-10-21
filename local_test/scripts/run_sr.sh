#!/usr/bin/env bash
# DEAP / Localize-MI end to end on the server.  From the repo root:
#
#   ./local_test/scripts/run_sr.sh deap smoke          # tiny run of every stage (~15 min)
#   ./local_test/scripts/run_sr.sh deap all            # full run
#   ./local_test/scripts/run_sr.sh localizemi smoke
#   ./local_test/scripts/run_sr.sh localizemi all
#   stages: prep  baselines  mae  stad  eval  all  smoke
#
# Residual STAD (model learns truth - anchor; needs prep + mae done already):
#   RESIDUAL=ridge nohup ./local_test/scripts/run_sr.sh localizemi stad > res.log 2>&1 &
#   RESIDUAL=ridge ./local_test/scripts/run_sr.sh localizemi eval
#
# Background it so it survives logout:
#   nohup ./local_test/scripts/run_sr.sh deap all > deap_all.log 2>&1 &
#
# Overrides: OUT, PY, GPU, MAE_EPOCHS, STAD_EPOCHS, LRS, SRC, BS, SEQUENTIAL=1, MAE_ARGS, CKPTS, MULTI_K, N_EVAL, RESUME=1, NPZ
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"
DS="${1:?usage: run_sr.sh deap|localizemi STAGE}"
stage="${2:-all}"

case "$DS" in
  deap)       SRC="${SRC:-/DATA/EEG-MTP/DEAP}";        PREP=data_prep/prep_deap.py
              DEF_LRS="16 8";   DEF_MAE=100; DEF_STAD=60;  DEF_BS=16 ;;
  localizemi) SRC="${SRC:-/DATA/EEG-MTP/Localize-MI}"; PREP=data_prep/prep_localizemi.py
              DEF_LRS="64 16";  DEF_MAE=200; DEF_STAD=150; DEF_BS=16 ;;
  *) echo "unknown dataset: $DS"; exit 1 ;;
esac
PY="${PY:-python}"
GPU="${GPU:-0}"
LRS="${LRS:-$DEF_LRS}"
MAE_EPOCHS="${MAE_EPOCHS:-$DEF_MAE}"
STAD_EPOCHS="${STAD_EPOCHS:-$DEF_STAD}"
BS="${BS:-$DEF_BS}"                 # smaller if the GPU is shared
N_EVAL="${N_EVAL:-0}"               # 0 = all test windows
OUT="${OUT:-/DATA/EEG-MTP/Abhishek-new/outputs/$DS}"
if [ "$stage" = smoke ]; then
  OUT="$OUT/smoke"; MAE_EPOCHS=1; STAD_EPOCHS=1; N_EVAL=64
fi
NPZ="${NPZ:-$OUT/${DS}_prc1.npz}"   # override to use a differently named prepared file
RESIDUAL="${RESIDUAL:-none}"        # none | idw | spline | ridge  (STAD learns truth - anchor)
TAG=""; [ "$RESIDUAL" != none ] && TAG="res${RESIDUAL}_"
MAE_DIR="$OUT/mae"
MAE="$MAE_DIR/fold_0/best_model.pth"
mkdir -p "$OUT/logs" "$OUT/results"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT/res_stad:${PYTHONPATH:-}"
say() { echo; echo "=== $(date '+%F %T')  [$DS] $*"; }

prep() {
  say "PrC-1 -> $NPZ"
  if [ "$DS" = deap ]; then
    extra=(--src "$SRC"); [ "$stage" = smoke ] && extra+=(--limit_trials 2)
  else
    extra=(--root "$SRC")
  fi
  $PY local_test/$PREP "${extra[@]}" ${PREP_EXTRA:-} --out "$NPZ" 2>&1 | tee "$OUT/logs/prep.log"
  test -f "$NPZ"
}

baselines() {
  say "interpolation baselines, test subjects (no GPU needed)"
  for L in $LRS; do
    $PY local_test/benchmarks/bench_npz_stad.py --npz "$NPZ" --lr_channels "$L" --n 0 \
        --out_json "$OUT/results/baselines_lr$L.json" 2>&1 | tee "$OUT/logs/baselines_lr$L.log"
  done
}

mae() {
  say "MAE on all channels, train subjects only ($MAE_EPOCHS epochs)"
  ( cd mae_pretrain_seed4 && $PY train_mae_31ch_kfold.py --npz "$NPZ" --array SR \
      --split_from_npz --epochs "$MAE_EPOCHS" --output_dir "$MAE_DIR" ${MAE_ARGS:-} ) \
      2>&1 | tee "$OUT/logs/mae.log"
  test -f "$MAE" || { echo "MAE checkpoint missing: $MAE"; exit 1; }
}

stad() {
  say "STAD for observed=$LRS ($STAD_EPOCHS epochs each, in parallel)"
  pids=()
  for L in $LRS; do
    # RESUME=1 continues from last_checkpoint.pth if one is there (a killed run
    # loses only the epoch it was in the middle of).
    resume=()
    if [ "${RESUME:-0}" = 1 ] && [ -f "$OUT/stad_${TAG}lr$L/last_checkpoint.pth" ]; then
      resume=(--resume_stad_checkpoint "$OUT/stad_${TAG}lr$L/last_checkpoint.pth" --resume_optimizer)
      echo "  observed=$L resuming from $OUT/stad_${TAG}lr$L/last_checkpoint.pth"
    fi
    ( cd res_stad && $PY train_fixed_montage.py --npz "$NPZ" --lr_channels "$L" "${resume[@]}" \
        --mae_kfold_dir "$MAE_DIR" --mae_fold 0 --freeze_mae --unfreeze_mae_epoch -1 \
        --no_intermediate_mfe --epochs "$STAD_EPOCHS" --batch_size "$BS" \
        --gen_val_batches 4 --residual_base "$RESIDUAL" --output_dir "$OUT/stad_${TAG}lr$L" ) \
        > "$OUT/logs/stad_${TAG}lr$L.log" 2>&1 &
    pid=$!; echo "  observed=$L  residual=$RESIDUAL  pid $pid  log $OUT/logs/stad_${TAG}lr$L.log"
    # SEQUENTIAL=1 runs one at a time (use if the GPU runs out of memory)
    if [ "${SEQUENTIAL:-0}" = 1 ]; then
      wait "$pid" || { tail -20 "$OUT/logs/stad_${TAG}lr$L.log"; exit 1; }
    else
      pids+=("$pid")
    fi
  done
  rc=0; for p in "${pids[@]+"${pids[@]}"}"; do wait "$p" || rc=1; done
  [ $rc = 0 ] || { echo "a STAD run failed -- see logs"; tail -20 "$OUT"/logs/stad_lr*.log; exit 1; }
}

evaluate() {
  say "final test: baselines + STAD on the same windows"
  for L in $LRS; do
    for CK in ${CKPTS:-best_gen_stad_model}; do
      f="$OUT/stad_${TAG}lr$L/$CK.pth"; [ -f "$f" ] || continue
      $PY local_test/benchmarks/bench_npz_stad.py --npz "$NPZ" --lr_channels "$L" --n "$N_EVAL" \
          --mae "$MAE" --stad "$f" --residual_base "$RESIDUAL" --multi_k "${MULTI_K:-4}" \
          --save_pred "$OUT/results/recon_stad_${TAG}lr${L}.npz" \
          --out_json "$OUT/results/stad_${TAG}lr${L}_$CK.json" \
          2>&1 | tee "$OUT/logs/eval_${TAG}lr${L}_$CK.log"
    done
  done
}

case "$stage" in
  prep) prep ;;
  baselines) baselines ;;
  mae) mae ;;
  stad) stad ;;
  eval) evaluate ;;
  smoke) prep; baselines; mae; stad; evaluate
         say "SMOKE OK -- every stage ran. Scores are meaningless (1 epoch)." ;;
  all) prep
       baselines > "$OUT/logs/baselines_all.log" 2>&1 &   # CPU, overlaps the GPU stages
       bpid=$!
       mae; stad
       wait "$bpid" || echo "baselines failed -- see $OUT/logs/baselines_all.log"
       evaluate ;;
  *) echo "unknown stage: $stage"; exit 1 ;;
esac
say "done: $stage   (results in $OUT/results, logs in $OUT/logs)"
