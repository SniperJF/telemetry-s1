#!/usr/bin/env bash
# Chain after the 2026-11-15 09:10 UTC scorer crash. Runs inside tmux dv-telemetry-item2-3 on the cloud GPU instance.
# Every step is guarded: exit code + UTC time go to logs/chain.log and the chain MOVES ON to the next step.
# Order: a) scale resume (GPU) -> b) seed aggregation -> c) item-4 LoRA SFT data/train/eval/summary (GPU, 7B then 3B)
#        -> d) final aggregation + STATUS.md.  DEV split only; the locked test split is never loaded.
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/ (override with ROOT=...)
cd "$ROOT" || exit 1
. "$ROOT/vllm_env.sh"            # loopback-only vLLM/torch.distributed
PY=$ROOT/.venv/bin/python
LOG=$ROOT/logs/chain.log
SCALE=$ROOT/runs/20261115_055836_scale
REUSE=$ROOT/runs/20261115_051645_run2_dev
STAMP=${CHAIN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}
LORA=$ROOT/runs/${STAMP}_lora
mkdir -p "$LORA" "$ROOT/logs"
echo "$LORA" > "$ROOT/logs/chain_lora_dir.txt"

step() {  # step <name> <cmd...>   never aborts the chain
  local name=$1; shift
  echo "STEP_START $name $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  local t0=$(date +%s)
  "$@"
  local rc=$?
  echo "STEP_END $name rc=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  if [ $rc -ne 0 ]; then echo "STEP_FAILED $name rc=$rc (chain continues)" >> "$LOG"; fi
  return 0
}

echo "CHAIN_START $(date -u +%Y-%m-%dT%H:%M:%SZ) lora_dir=$LORA pid=$$" >> "$LOG"

# a) resume the scale run (rescore finished model x seed raws with the fixed scorer, generate the rest)
step a_scale_resume bash "$ROOT/src/launch_scale_resume.sh"

# b) across-seed aggregation on whatever finished
step b_aggregate "$PY" "$ROOT/src/aggregate_seeds.py" --run "$SCALE"

# c) item 4: LoRA SFT on TRAIN-split data, dev eval with the same prompts as the scale run
step c1_sft_data "$PY" "$ROOT/src/sft_data.py" --config "$ROOT/configs/sft_train.yaml" --out "$LORA/sft"
step c2_train_7b "$PY" "$ROOT/src/train_lora.py" --data "$LORA/sft/sft_train.jsonl" --val "$LORA/sft/sft_val.jsonl" \
  --base "$ROOT/models/Qwen2.5-7B-Instruct" --out "$LORA/lora_Qwen2.5-7B-Instruct" \
  --merged-out "$ROOT/models/Qwen2.5-7B-Instruct-lora-sft" --epochs 2 --lr 1e-4 --rank 16 --alpha 32 \
  --max-len 6144 --tokens-per-batch 16384 --grad-accum 2 --tag "lora_train Qwen2.5-7B-Instruct"
step c3_eval_7b "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/run_lora_eval.yaml" --reuse-run "$REUSE" \
  --name lora --out-dir "$LORA" --models Qwen2.5-7B-Instruct-lora-sft
step c4_summary_7b "$PY" "$ROOT/src/lora_summary.py" --lora-run "$LORA" --base-run "$SCALE" \
  --pairs Qwen2.5-7B-Instruct-lora-sft:Qwen2.5-7B-Instruct
step c5_train_3b "$PY" "$ROOT/src/train_lora.py" --data "$LORA/sft/sft_train.jsonl" --val "$LORA/sft/sft_val.jsonl" \
  --base "$ROOT/models/Qwen2.5-3B-Instruct" --out "$LORA/lora_Qwen2.5-3B-Instruct" \
  --merged-out "$ROOT/models/Qwen2.5-3B-Instruct-lora-sft" --epochs 2 --lr 1e-4 --rank 16 --alpha 32 \
  --max-len 6144 --tokens-per-batch 16384 --grad-accum 2 --tag "lora_train Qwen2.5-3B-Instruct"
step c6_eval_3b "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/run_lora_eval.yaml" --reuse-run "$REUSE" \
  --name lora --out-dir "$LORA"
step c7_summary_both "$PY" "$ROOT/src/lora_summary.py" --lora-run "$LORA" --base-run "$SCALE" \
  --pairs Qwen2.5-7B-Instruct-lora-sft:Qwen2.5-7B-Instruct Qwen2.5-3B-Instruct-lora-sft:Qwen2.5-3B-Instruct

# d) final aggregation + STATUS.md
step d_aggregate "$PY" "$ROOT/src/aggregate_seeds.py" --run "$SCALE"
step d_status "$PY" "$ROOT/src/write_status.py" --scale "$SCALE" --lora "$LORA"
echo "CHAIN_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
