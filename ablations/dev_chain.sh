#!/bin/bash
# dv-ts1abl DEV ablation chain: 4 models x seeds 0,1,2 on one fully idle H200 on the GPU server. Resumable (existing raw files are scored only).
A=${ABL_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
R=${REPRO_DIR:-$(cd "$(dirname "$0")/.." && pwd)/code}
export PATH=$R/venv/bin:$PATH
export TMPDIR=$R/tmp HF_HOME=$R/hf_home HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
cd $A/work
G=${G:-0}
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader | tr -d ' ')
S=$A/logs/dev_status.txt
st(){ echo "$1 $(date -u +%FT%TZ)" >> $S; }
idle(){
  local M N
  M=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  N=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$UUID")
  [ "$M" = 0 ] && [ "$N" = 0 ]
}
st "DEV_CHAIN_START gpu$G"
for M in Qwen2.5-7B-Instruct Qwen2.5-7B-Instruct-lora-sft-v2-retrain Qwen2.5-3B-Instruct Qwen2.5-3B-Instruct-lora-sft-v2-retrain; do
  for SEED in 0 1 2; do
    RAW=runs/abl_dev/raw_${M}_seed${SEED}.jsonl
    if [ ! -f "$RAW" ]; then
      # wait for a fully idle GPU, polling every 60 s, up to 12 h
      W=0
      until idle; do
        [ $W -ge 43200 ] && { st "DEV_FAILED gpu$G never idle within 12h before $M seed$SEED"; echo "FAILED dev" > $A/logs/DEV_FAILED; exit 2; }
        sleep 60; W=$((W+60))
      done
    fi
    echo "dev $M seed$SEED gpu$G start $(date -u +%FT%TZ)" >> $A/GPU_HOURS.log
    CUDA_VISIBLE_DEVICES=$G $R/venv/bin/python ../code/run_ablation.py --split dev --windows dev_windows --out-dir runs/abl_dev \
      --models $M --seeds $SEED > $A/logs/dev_${M}_s${SEED}.log 2>&1
    rc=$?
    echo "dev $M seed$SEED gpu$G end $(date -u +%FT%TZ) rc=$rc" >> $A/GPU_HOURS.log
    st "DEV $M seed$SEED rc=$rc"
    if [ $rc -ne 0 ]; then st "DEV_FAILED $M seed$SEED rc=$rc"; echo "FAILED dev $M seed$SEED rc=$rc" > $A/logs/DEV_FAILED; exit 1; fi
  done
done
st DEV_CHAIN_END
echo DONE > $A/logs/DEV_DONE
