#!/bin/bash
# dv-ts1abl TEST arm chain: ARM=anchors|ablations, 4 models x seeds 0,1,2 on one fully idle H200 on the GPU server.
# Resumable: an existing raw file is scored only, never regenerated. Post-hoc test windows (POSTHOC_NOT_LOCKED_TEST).
ARM=${ARM:?set ARM=anchors or ARM=ablations}
case "$ARM" in anchors|ablations) ;; *) echo "bad ARM"; exit 3;; esac
A=${ABL_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
R=${REPRO_DIR:-$(cd "$(dirname "$0")/.." && pwd)/code}
export PATH=$R/venv/bin:$PATH
export TMPDIR=$R/tmp HF_HOME=$R/hf_home HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
cd $A/work
G=${G:-0}
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader | tr -d ' ')
S=$A/logs/test_${ARM}_status.txt
AU=$ARM
st(){ echo "$1 $(date -u +%FT%TZ)" >> $S; }
idle(){
  local M N
  M=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  N=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$UUID")
  [ "$M" = 0 ] && [ "$N" = 0 ]
}
[ -f $A/logs/FREEZE_OK ] || { st "TEST_${AU}_REFUSED freeze not recorded"; exit 4; }
if [ "$ARM" = ablations ]; then
  [ -f $A/logs/ANCHORS_MATCH ] || { st "TEST_ablations_REFUSED anchors not confirmed matching"; exit 5; }
fi
st "TEST_${AU}_CHAIN_START gpu$G"
for M in Qwen2.5-7B-Instruct Qwen2.5-7B-Instruct-lora-sft-v2-retrain Qwen2.5-3B-Instruct Qwen2.5-3B-Instruct-lora-sft-v2-retrain; do
  for SEED in 0 1 2; do
    RAW=runs/abl_test/raw_${M}_seed${SEED}_${ARM}.jsonl
    if [ ! -f "$RAW" ]; then
      W=0
      until idle; do
        [ $W -ge 43200 ] && { st "TEST_${AU}_FAILED gpu$G never idle within 12h before $M seed$SEED"; exit 2; }
        sleep 60; W=$((W+60))
      done
    fi
    echo "test_$ARM $M seed$SEED gpu$G start $(date -u +%FT%TZ)" >> $A/GPU_HOURS.log
    CUDA_VISIBLE_DEVICES=$G $R/venv/bin/python ../code/run_ablation_arms.py --split test --windows runs/20261215_posthoc_test_windows/w \
      --out-dir runs/abl_test --arm $ARM --models $M --seeds $SEED > $A/logs/test_${ARM}_${M}_s${SEED}.log 2>&1
    rc=$?
    echo "test_$ARM $M seed$SEED gpu$G end $(date -u +%FT%TZ) rc=$rc" >> $A/GPU_HOURS.log
    st "TEST_$AU $M seed$SEED rc=$rc"
    if [ $rc -ne 0 ]; then st "TEST_${AU}_FAILED $M seed$SEED rc=$rc"; exit 1; fi
  done
done
st "TEST_${AU}_CHAIN_END"
echo DONE > $A/logs/TEST_${AU}_DONE
