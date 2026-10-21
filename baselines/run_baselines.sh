#!/usr/bin/env bash
# Baseline experiments for the paper. Run from anywhere; nothing in results is modified.
#
#   nohup bash baselines/run_baselines.sh > ./outputs/baselines.log 2>&1 &
#
# STEPS="zeroshot cnn clsonly"   which baselines to run (default: all, cheapest first)
# SEEDS="0 1 2"                  seeds for CNN/ViT and the classification-only adapter
# RESUME=1                       skip a step whose output already exists
# LIMIT=64                       smoke test on a subset (no tables)
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CODE_DIR=${CODE_DIR:-$ROOT/src}
ORIG=${ORIG:-$ROOT/results}
NEW=${NEW:-$ROOT/outputs}
OUT=$NEW/baselines_results
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
BOXES=${BOXES:-$ORIG/rq3_rq4_rq5_per_image.jsonl}      # joint seed-0 model's predicted boxes
TRAIN_JSONL=${TRAIN_JSONL:-${DATASET:-$ROOT/dataset}/joint_train.jsonl}
STEPS=${STEPS:-"zeroshot cnn clsonly"}
SEEDS=${SEEDS:-"0 1 2"}
BS=${BS:-32}
LIMIT_ARG=""; [ -n "${LIMIT:-}" ] && LIMIT_ARG="--limit $LIMIT"
mkdir -p "$OUT" "$NEW/logs_baselines"
skip() { [ "${RESUME:-}" = 1 ] && [ -s "$1" ] && { echo "   (skipped: $1 exists)"; return 0; }; return 1; }
[ -s "$BOXES" ] || { echo "missing $BOXES"; exit 1; }

for STEP in $STEPS; do
  case $STEP in
  zeroshot)
    echo "== A1. zero-shot Qwen2-VL-2B (no adapter)"
    skip "$OUT/rq3_rq4_rq5_summary_zeroshot.json" || \
      $PY "$HERE/run_zero_shot.py" --code-dir "$CODE_DIR" --out-dir "$OUT" --boxes-from "$BOXES" --batch-size "$BS" $LIMIT_ARG \
        2>&1 | tee "$NEW/logs_baselines/zeroshot.log" ;;
  cnn)
    for S in $SEEDS; do
      for M in "resnet50 microsoft/resnet-50" "vitb16 google/vit-base-patch16-224"; do
        set -- $M; NAME=$1; HF=$2
        echo "== B. $NAME seed $S"
        skip "$OUT/rq3_rq4_rq5_summary_${NAME}_seed$S.json" || \
          $PY "$HERE/train_cnn_baseline.py" --code-dir "$CODE_DIR" --hf-model "$HF" --name "$NAME" --seed "$S" \
            --out-dir "$OUT" --boxes-from "$BOXES" --train-jsonl "$TRAIN_JSONL" $LIMIT_ARG \
            2>&1 | tee "$NEW/logs_baselines/${NAME}_seed$S.log"
      done
    done ;;
  clsonly)
    CLS_JSONL=${TRAIN_JSONL/joint_train/cls_only_train}
    [ -s "$CLS_JSONL" ] || $PY "$HERE/build_cls_only_data.py" "$TRAIN_JSONL" "$CLS_JSONL"
    for S in $SEEDS; do
      AD=$OUT/qwen2vl_clsonly_lora_seed$S
      echo "== A2. classification-only adapter seed $S: train"
      skip "$AD/epoch_3/adapter_model.safetensors" || \
        $PY "$CODE_DIR/train_joint_lora.py" --train-jsonl "$CLS_JSONL" --output-dir "$AD" --seed "$S" \
          2>&1 | tee "$NEW/logs_baselines/clsonly_train_seed$S.log"
      echo "== A2. classification-only adapter seed $S: evaluate"
      skip "$OUT/rq3_rq4_rq5_summary_clsonly_seed$S.json" || \
        $PY "$HERE/run_cls_only_eval.py" --code-dir "$CODE_DIR" --adapter-dir "$AD/epoch_3" --out-dir "$OUT" \
          --boxes-from "$BOXES" --tag "_clsonly_seed$S" --batch-size "$BS" \
          2>&1 | tee "$NEW/logs_baselines/clsonly_eval_seed$S.log"
    done ;;
  *) echo "unknown step $STEP"; exit 1 ;;
  esac
done

if [ -z "${LIMIT:-}" ]; then
  echo "== tables"
  $PY -I "$HERE/make_baseline_tables.py" --orig "$ORIG" --base "$OUT" --out "$NEW/baseline_tables"
fi
echo "DONE baselines: $NEW/baseline_tables/"
