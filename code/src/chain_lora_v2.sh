#!/usr/bin/env bash
# LoRA v2 chain (PREREG_DEVIATIONS item 13). Runs inside tmux dv-telemetry-lora-v2 on the cloud GPU instance.
# Every step is guarded: rc + UTC time go to logs/chain_v2.log and the chain MOVES ON. A model's full eval runs only if
# its 5-prompt sanity generation parsed (sanity_gen.py rc=0). DEV split only; the locked test split is never loaded.
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/ (override with ROOT=...)
cd "$ROOT" || exit 1
. "$ROOT/vllm_env.sh"            # loopback-only vLLM/torch.distributed
PY=$ROOT/.venv/bin/python
LOG=$ROOT/logs/chain_v2.log
SCALE=$ROOT/runs/20261115_055836_scale
REUSE=$ROOT/runs/20261115_051645_run2_dev
V1=$ROOT/runs/20261115_182258_lora
SFT=$V1/sft
STAMP=${CHAIN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}
V2=$ROOT/runs/${STAMP}_lora_v2
CFG=$ROOT/configs/run_lora_eval_v2.yaml
mkdir -p "$V2" "$ROOT/logs"
echo "$V2" > "$ROOT/logs/chain_v2_dir.txt"
cp -p "$CFG" "$ROOT/src/train_lora.py" "$ROOT/src/chain_lora_v2.sh" "$V2/" 2>/dev/null

step() {  # step <name> <cmd...>   never aborts the chain; returns the command's rc
  local name=$1; shift
  echo "STEP_START $name $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  local t0=$(date +%s)
  "$@"
  local rc=$?
  echo "STEP_END $name rc=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  if [ $rc -ne 0 ]; then echo "STEP_FAILED $name rc=$rc (chain continues)" >> "$LOG"; fi
  return $rc
}
skip() { echo "STEP_SKIPPED $1 reason=$2 $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"; }

TRAIN_ARGS="--data $SFT/sft_train.jsonl --val $SFT/sft_val.jsonl --epochs 2 --lr 1e-4 --rank 16 --alpha 32 --max-len 6144 --tokens-per-batch 16384 --grad-accum 2"
echo "CHAIN_START $(date -u +%Y-%m-%dT%H:%M:%SZ) v2_dir=$V2 pid=$$" >> "$LOG"

# 0) GPU smoke: 60 optimizer steps on 7B (past the v1 failure at step 51); nothing saved
step s0_smoke_7b "$PY" "$ROOT/src/train_lora.py" $TRAIN_ARGS --base "$ROOT/models/Qwen2.5-7B-Instruct" \
  --out "$V2/smoke_Qwen2.5-7B-Instruct" --max-steps 60 --smoke --tag "lora_v2_smoke Qwen2.5-7B-Instruct"

PASSED=()
for SZ in 7B 3B; do
  BASE=Qwen2.5-${SZ}-Instruct
  M=${BASE}-lora-sft-v2
  step t_train_$SZ "$PY" "$ROOT/src/train_lora.py" $TRAIN_ARGS --base "$ROOT/models/$BASE" --out "$V2/lora_$BASE" \
    --merged-out "$ROOT/models/$M" --tag "lora_v2_train $BASE"
  if step g_sanity_$SZ "$PY" "$ROOT/src/sanity_gen.py" --config "$CFG" --reuse-run "$REUSE" --model "$M" --out "$V2"; then
    PASSED+=("$M")
    step e_eval_$SZ "$PY" "$ROOT/src/run_scale.py" --config "$CFG" --reuse-run "$REUSE" --name lora_v2 --out-dir "$V2" --models "${PASSED[@]}"
  else
    skip e_eval_$SZ "sanity_failed_or_model_missing"
  fi
done

# summaries (CPU)
step x_abstain_recount_v2 "$PY" "$ROOT/src/abstain_recount.py" --run "$V2"
step x_lora_summary "$PY" "$ROOT/src/lora_summary.py" --lora-run "$V2" --base-run "$SCALE" \
  --pairs Qwen2.5-7B-Instruct-lora-sft-v2:Qwen2.5-7B-Instruct Qwen2.5-3B-Instruct-lora-sft-v2:Qwen2.5-3B-Instruct
step x_agg_v2 "$PY" "$ROOT/src/aggregate_seeds.py" --run "$V2"
step x_agg_scale "$PY" "$ROOT/src/aggregate_seeds.py" --run "$SCALE"
step x_kill_test "$PY" "$ROOT/src/kill_test.py" --run "$SCALE"
step x_status "$PY" "$ROOT/src/write_status.py" --scale "$SCALE" --lora "$V1" "$V2" \
  --chain chain.log:dv-telemetry-item2-3 chain_v2.log:dv-telemetry-lora-v2
echo "CHAIN_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
