#!/usr/bin/env bash
# Re-run every evaluation from the saved LoRA adapters into a NEW folder and check the paper's tables.
#
#   cd . && bash outputs/code/verify_reproduce.sh            # full run
#   LIMIT=64 bash outputs/code/verify_reproduce.sh                       # quick pipeline test
#   TEX=/path/to/main_corrected.tex ...                                               # paper to check
#
# Nothing in results is modified. Everything is written to outputs/.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CODE_DIR=${CODE_DIR:-$ROOT/src}                 # eval_grounding.py, eval_rq3_rq4_rq5.py, ...
ORIG=${ORIG:-$ROOT/results}                       # original results + adapters (read only)
NEW=${NEW:-$ROOT/outputs}
FRESH=$NEW/fresh_results
HERE=$(cd "$(dirname "$0")" && pwd)
TEX=${TEX:?set TEX=/path/to/main.tex (the paper source to check)}
BS=${BS:-32}
PY=${PYTHON:-python}
LIMIT_ARG=""; [ -n "${LIMIT:-}" ] && LIMIT_ARG="--limit $LIMIT"
mkdir -p "$FRESH" "$NEW/logs"
# RESUME=1 skips a step whose output file already exists; SEEDS="2" runs only some seeds.
skip() { [ "${RESUME:-}" = 1 ] && [ -s "$1" ] && { echo "   (skipped: $1 exists)"; return 0; }; return 1; }
cd "$CODE_DIR"

echo "== 0. provenance"
$PY "$HERE/provenance.py" --results "$ORIG" --dataset "${DATASET:-$ROOT/dataset}" --out "$NEW/provenance.json" | tee "$NEW/logs/provenance.log"

for S in ${SEEDS:-0 1 2}; do
  ADAPTER=$ORIG/qwen2vl_joint_lora_seed$S/epoch_3
  [ -d "$ADAPTER" ] || { echo "missing adapter $ADAPTER"; exit 1; }
  if [ "$S" = 0 ]; then RQ=""; GR="_joint"; else RQ="_seed$S"; GR="_joint_seed$S"; fi
  echo "== seed $S: localisation (RQ1, RQ2)"
  skip "$FRESH/grounding_eval_summary$GR.json" || $PY "$HERE/run_grounding_eval.py" --code-dir "$CODE_DIR" --adapter-dir "$ADAPTER" --out-dir "$FRESH" --tag "$GR" \
      2>&1 | tee "$NEW/logs/grounding_seed$S.log"
  echo "== seed $S: classification, predicted crops, controls, RQ5"
  skip "$FRESH/rq3_rq4_rq5_summary$RQ.json" || $PY eval_rq3_rq4_rq5.py --adapter-dir "$ADAPTER" --out-dir "$FRESH" --tag "$RQ" --batch-size "$BS" --seed 0 $LIMIT_ARG \
      2>&1 | tee "$NEW/logs/rq3_rq4_rq5_seed$S.log"
  echo "== seed $S: prompt robustness"
  skip "$FRESH/prompt_robustness_summary$RQ.json" || $PY eval_prompt_robustness.py --adapter-dir "$ADAPTER" --out-dir "$FRESH" --tag "$RQ" --batch-size "$BS" --seed 0 $LIMIT_ARG \
      2>&1 | tee "$NEW/logs/prompt_seed$S.log"
done

echo "== grounding baselines (full-image box, level prior) from the fresh seed-0 predictions"
skip "$FRESH/grounding_baseline_checks_joint.json" || $PY "$HERE/run_baseline_checks.py" --code-dir "$CODE_DIR" --pred "$FRESH/grounding_predictions_test_joint.jsonl" \
    --out-dir "$FRESH" --tag _joint 2>&1 | tee "$NEW/logs/baseline_checks.log"

echo "== colour-only baselines (use the fresh seed-0 VLM results)"
skip "$FRESH/colour_baseline_summary.json" || $PY colour_baseline_rq5.py --vlm-jsonl "$FRESH/rq3_rq4_rq5_per_image.jsonl" --out-dir "$FRESH" \
    2>&1 | tee "$NEW/logs/colour_baseline.log"

echo "== seed aggregate"
skip "$FRESH/seed_aggregate.json" || $PY aggregate_seeds.py --results-dir "$FRESH" --out "$FRESH/seed_aggregate.json" 2>&1 | tee "$NEW/logs/aggregate.log" || true

echo "== fresh vs original raw outputs"
$PY "$HERE/compare_fresh_vs_original.py" --orig "$ORIG" --fresh "$FRESH" --out "$NEW/fresh_vs_original.txt"

if [ -n "${LIMIT:-}" ]; then echo "LIMIT set: skipping paper-table check (subset run)."; exit 0; fi
echo "== regenerate every table from the fresh results and check them against the paper"
$PY -I "$HERE/make_tables.py" --results-dir "$FRESH" --tex "$TEX" --out "$NEW/paper_check_fresh"
echo "== same check on the ORIGINAL results folder"
$PY -I "$HERE/make_tables.py" --results-dir "$ORIG" --tex "$TEX" --out "$NEW/paper_check_original" || true
echo
echo "DONE. Read: $NEW/paper_check_fresh/verification_report.txt  and  $NEW/fresh_vs_original.txt"
