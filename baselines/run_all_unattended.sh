#!/usr/bin/env bash
# FULL baseline training + evaluation, unattended.
#   Stream A (long):  classification-only LoRA, seeds 0,1,2 (train + evaluate)
#   Stream B:         zero-shot Qwen2-VL-2B, then ResNet-50 and ViT-B/16, seeds 0,1,2 (train + evaluate)
# Both streams run in parallel on the one GPU. Each step is retried once; a failed step does not stop the rest.
# At the end the comparison tables are built. Start with:
#   cd . && nohup bash outputs/baselines/run_all_unattended.sh > outputs/baselines_master.log 2>&1 &
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; NEW=$ROOT/outputs; RB=$ROOT/baselines/run_baselines.sh
CODE_DIR=${CODE_DIR:-$ROOT/src}; ORIG=${ORIG:-$ROOT/results}; PY=${PYTHON:-python}
cd "$ROOT"
rm -f "$NEW/baselines_FAILED.txt" "$NEW/baselines_ALL_DONE.txt"

# ---- preflight: fail now, not after hours ----
bad=0
for f in "$RB" "$CODE_DIR/train_joint_lora.py" "$CODE_DIR/eval_rq3_rq4_rq5.py" "$CODE_DIR/eval_grounding.py" \
         "$ORIG/rq3_rq4_rq5_per_image.jsonl" "${DATASET:-$ROOT/dataset}/joint_train.jsonl" "${DATASET:-$ROOT/dataset}/consolidated_metadata.json" \
         "$ROOT/baselines/train_cnn_baseline.py" "$ROOT/baselines/run_zero_shot.py" "$ROOT/baselines/run_cls_only_eval.py"; do
  [ -s "$f" ] || { echo "PREFLIGHT: missing $f"; bad=1; }
done
$PY -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| cuda', torch.cuda.is_available())" || bad=1
[ $bad = 0 ] || { echo "preflight failed - nothing started"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
echo "started $(date)"

try() { local name=$1; shift; "$@" || { echo "retry: $name"; "$@"; } || echo "$name FAILED (see its log)" >> "$NEW/baselines_FAILED.txt"; }
streamA() { for S in 0 1 2; do
  try "clsonly seed $S" env RESUME=1 STEPS=clsonly SEEDS=$S bash "$RB" > "$NEW/baselines_clsonly_seed$S.log" 2>&1; done; echo "stream A done $(date)"; }
streamB() {
  try "zeroshot" env RESUME=1 STEPS=zeroshot bash "$RB" > "$NEW/baselines_zeroshot.log" 2>&1
  for S in 0 1 2; do
    try "cnn seed $S" env RESUME=1 STEPS=cnn SEEDS=$S bash "$RB" > "$NEW/baselines_cnn_seed$S.log" 2>&1; done; echo "stream B done $(date)"; }
streamA & streamB & wait
$PY -I "$ROOT/baselines/make_baseline_tables.py" --orig "$ORIG" --base "$NEW/baselines_results" --out "$NEW/baseline_tables" > "$NEW/baseline_tables.log" 2>&1
date > "$NEW/baselines_ALL_DONE.txt"
echo "ALL DONE $(date)"; [ -f "$NEW/baselines_FAILED.txt" ] && { echo "FAILED STEPS:"; cat "$NEW/baselines_FAILED.txt"; }
