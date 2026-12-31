#!/usr/bin/env bash
# Resume item-3 scale run into the SAME run dir; loopback-only vLLM env.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/ (override with ROOT=...)
cd "$ROOT"
. "$ROOT/vllm_env.sh"
echo "RESUME_START $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$ROOT/logs/item2_3_chain.log"
$ROOT/.venv/bin/python src/run_scale.py --config configs/run_scale.yaml --reuse-run "$ROOT/runs/20261115_051645_run2_dev" --name scale --out-dir "$ROOT/runs/20261115_055836_scale" 2>&1 | tee -a "$ROOT/logs/scale.log"
echo "RESUME_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$ROOT/logs/item2_3_chain.log"
