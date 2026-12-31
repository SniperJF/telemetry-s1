#!/usr/bin/env bash
# Telemetry S1 one-command reproduction of the LoRA v2 adapters + a DEV-split sanity eval.
#   bash repro.sh                 # everything (needs 1-2 GPUs with >= 80 GB, ~25 GB disk for data, ~40 GB for models)
#   STEPS="env data" bash repro.sh  # a subset: env data models splits lstm sft train dev
# The LOCKED TEST split is never evaluated here: src/test_guard.py allows one locked-test run per protocol, by design.
set -euo pipefail
cd "$(dirname "$0")/code"   # pipeline code, configs, tools and checksums live in code/
STEPS=${STEPS:-"env data models splits lstm sft train dev"}
GPU_7B=${GPU_7B:-0}; GPU_3B=${GPU_3B:-1}          # set both to 0 on a single-GPU machine (runs sequentially)
DEV_SEEDS=${DEV_SEEDS:-"0 1 2"}
PY=.venv/bin/python
has() { [[ " $STEPS " == *" $1 "* ]]; }
. ./vllm_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
SFT=runs/lora_v2_repro/sft

if has env; then
  python3.12 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -r requirements-lock.txt
fi
has data && bash tools/download_data.sh
if has models; then $PY tools/download_base_models.py; bash tools/third_party.sh; fi
if has splits; then
  $PY src/prep_splits.py
  sha256sum -c checksums/splits.sha256
  # Rebuild the DEV run-2 event list; src/train_lstm.py picks its channels from it (CPU, no LLM).
  $PY src/run.py --config configs/run2_dev.yaml --name run2_dev_dry --dry
  mkdir -p runs/20261115_051645_run2_dev
  cp "$(ls -dt runs/*_run2_dev_dry | head -1)/events_used.json" runs/20261115_051645_run2_dev/events_used.json
fi
if has lstm; then
  CUDA_VISIBLE_DEVICES=$GPU_7B $PY src/train_lstm.py
  CUDA_VISIBLE_DEVICES=$GPU_7B $PY src/train_lstm_ext.py
fi
if has sft; then
  # Default: paper-faithful SFT data. On 2026-11-15 the detector named "lstm_telemanom" was the static-threshold LSTM
  # (now "lstm_static", v1 bank); the frozen code now uses that name for the Telemanom NDT detector (item 16, 2026-11-18).
  # SFT_VARIANT=frozen runs src/sft_data.py exactly as frozen (NDT detector; gives noticeably different prompts).
  if [ "${SFT_VARIANT:-paper}" = frozen ]; then $PY src/sft_data.py --config configs/sft_train.yaml --out $SFT
  else CUDA_VISIBLE_DEVICES=$GPU_7B $PY tools/sft_data_paper_detector.py --config configs/sft_train.yaml --out $SFT; fi
  echo "sft_train.jsonl sha256 $(sha256sum $SFT/sft_train.jsonl | cut -d' ' -f1)"
  echo "paper (Nov 15 2026) sha256 c9ea63aa568410131ad883695597a3859aa2a9cadfbc04f32893feae394ff0e3 (see checksums/EXPECTED.md)"
fi
train() { CUDA_VISIBLE_DEVICES=$2 $PY src/train_lora.py --data $SFT/sft_train.jsonl --val $SFT/sft_val.jsonl \
    --epochs 2 --lr 1e-4 --rank 16 --alpha 32 --max-len 6144 --tokens-per-batch 16384 --grad-accum 2 \
    --base models/Qwen2.5-$1-Instruct --out runs/lora_v2_repro/lora_Qwen2.5-$1-Instruct \
    --merged-out models/Qwen2.5-$1-Instruct-lora-sft-v2-retrain --tag "lora_v2_repro Qwen2.5-$1-Instruct"; }
if has train; then
  if [ "$GPU_7B" != "$GPU_3B" ]; then train 7B $GPU_7B & p=$!; train 3B $GPU_3B; wait $p
  else train 7B $GPU_7B; train 3B $GPU_3B; fi
fi
if has dev; then
  [ -f runs/dev_windows/windows.pkl ] || $PY src/build_windows.py --config configs/run2_dev.yaml --out runs/dev_windows
  for SZ in 7B 3B; do
    G=$GPU_7B; [ $SZ = 3B ] && G=$GPU_3B
    mkdir -p runs/dev_lora_v2_retrain
    CUDA_VISIBLE_DEVICES=$G $PY src/run_scale.py --config configs/dev_lora_v2_retrain.yaml --reuse-run runs/dev_windows \
      --name dev_lora_v2_retrain --out-dir runs/dev_lora_v2_retrain --models Qwen2.5-$SZ-Instruct-lora-sft-v2-retrain --seeds $DEV_SEEDS
  done
  echo "DEV results: runs/dev_lora_v2_retrain/indep_sum_*.json (compare with the paper's DEV LoRA v2 tables)"
fi
echo REPRO_DONE
