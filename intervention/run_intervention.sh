#!/usr/bin/env bash
# Intervention controls for seeds 0-2 (about 10 min per seed). Run after the verification job finishes.
#   nohup bash ./outputs/intervention/run_intervention.sh > ./outputs/intervention.log 2>&1 &
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; CODE_DIR=${CODE_DIR:-$ROOT/src}; ORIG=${ORIG:-$ROOT/results}
NEW=${NEW:-$ROOT/outputs}; OUT=$NEW/intervention_results; HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python}
LIMIT_ARG=""; [ -n "${LIMIT:-}" ] && LIMIT_ARG="--limit $LIMIT"
mkdir -p "$OUT" "$NEW/logs_baselines"
for S in ${SEEDS:-0 1 2}; do
  if [ "$S" = 0 ]; then RQ=""; else RQ="_seed$S"; fi
  [ "${RESUME:-}" = 1 ] && [ -s "$OUT/intervention_summary_seed$S.json" ] && { echo "skip seed $S"; continue; }
  $PY "$HERE/run_intervention.py" --code-dir "$CODE_DIR" --adapter-dir "$ORIG/qwen2vl_joint_lora_seed$S/epoch_3" \
      --per-image "$ORIG/rq3_rq4_rq5_per_image$RQ.jsonl" --out-dir "$OUT" --tag "_seed$S" --seed "$S" $LIMIT_ARG \
      2>&1 | tee "$NEW/logs_baselines/intervention_seed$S.log"
done
[ -z "${LIMIT:-}" ] && $PY "$HERE/make_intervention_table.py" "$OUT" "$NEW/intervention_tables"
echo DONE intervention
