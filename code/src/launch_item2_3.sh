#!/usr/bin/env bash
# Chain: LSTM train -> detector eval -> T=0 lstm claims -> indep score -> scale (n=8, 3 seeds).
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/ (override with ROOT=...)
PY=$ROOT/.venv/bin/python
cd "$ROOT"
export PATH="$ROOT/.venv/bin:$PATH"
echo "START_CHAIN $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$ROOT/logs/item2_3_chain.log"

echo "=== train LSTM ===" | tee -a "$ROOT/logs/item2_3_chain.log"
$PY src/train_lstm.py 2>&1 | tee -a "$ROOT/logs/lstm_train.log"
echo "=== eval detectors ===" | tee -a "$ROOT/logs/item2_3_chain.log"
$PY src/eval_detectors.py --run "$ROOT/runs/20261115_051645_run2_dev" 2>&1 | tee -a "$ROOT/logs/detector_eval.log"
echo "=== T=0 lstm claims ===" | tee -a "$ROOT/logs/item2_3_chain.log"
$PY src/run.py --config configs/lstm_dev.yaml --name lstm_dev 2>&1 | tee -a "$ROOT/logs/lstm_dev_claims.log"
LSTM_RUN=$(ls -dt "$ROOT"/runs/*_lstm_dev | head -1)
echo "LSTM_RUN=$LSTM_RUN" | tee -a "$ROOT/logs/item2_3_chain.log"
$PY src/indep_score.py --run "$LSTM_RUN" 2>&1 | tee -a "$ROOT/logs/lstm_dev_indep.log"
echo "=== scale n=8 T=0.7 ===" | tee -a "$ROOT/logs/item2_3_chain.log"
$PY src/run_scale.py --config configs/run_scale.yaml --reuse-run "$ROOT/runs/20261115_051645_run2_dev" --name scale 2>&1 | tee -a "$ROOT/logs/scale.log"
echo "CHAIN_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$ROOT/logs/item2_3_chain.log"
