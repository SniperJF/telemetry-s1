# Source before ANY vLLM/torch.distributed job on this machine: keep every listener on loopback (listeners on localhost only).
export VLLM_HOST_IP=127.0.0.1
export VLLM_LOOPBACK_IP=127.0.0.1
export MASTER_ADDR=127.0.0.1
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo
export TP_SOCKET_IFNAME=lo
export PATH=${VENV_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.venv}/bin:$PATH
