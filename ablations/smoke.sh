#!/bin/bash
A=${ABL_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
R=${REPRO_DIR:-$(cd "$(dirname "$0")/.." && pwd)/code}
export PATH=$R/venv/bin:$PATH
export TMPDIR=$R/tmp HF_HOME=$R/hf_home HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
cd $A/work
G=0
M=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
N=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader | tr -d ' ')")
echo "gpu$G mem=$M procs=$N"
if [ "$M" != 0 ] || [ "$N" != 0 ]; then echo "SMOKE_SKIP gpu$G not idle"; exit 3; fi
echo "smoke2 gpu$G start $(date -u +%FT%TZ)" >> $A/GPU_HOURS.log
T0=$(date +%s)
CUDA_VISIBLE_DEVICES=$G $R/venv/bin/python ../code/run_ablation.py --split dev --windows dev_windows --out-dir runs/abl_smoke_dev --models Qwen2.5-7B-Instruct --seeds 0 --smoke-events 2 > $A/logs/smoke2.log 2>&1
rc=$?
echo "smoke2 gpu$G end $(date -u +%FT%TZ) rc=$rc wall_s=$(( $(date +%s) - T0 ))" >> $A/GPU_HOURS.log
echo "SMOKE_DONE rc=$rc"
