#!/usr/bin/env bash
# LOCKED-TEST chain + DEV paper extras (TEST_PREREG.md). Runs inside tmux dv-telemetry-test.
# Log: logs/chain_test.log (STEP_START / STEP_END rc wall_s / STEP_FAILED / STEP_SKIPPED, same format as earlier chains).
# Rules: (1) test_guard verifies TEST_PREREG.sha256 + the src manifest before anything; (2) the locked test is generated ONCE:
# a failed test-generation step is recorded and all LATER test-generation steps are skipped -- nothing is ever re-run
# automatically (run_scale also never regenerates an existing raw file); scoring of whatever exists still runs;
# (3) extras steps never stop the chain (rc recorded, continue); (4) before every GPU step the GPU must have no compute
# process (otherwise wait + log; never launch next to a foreign job).
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/
cd "$ROOT" || exit 1
. "$ROOT/vllm_env.sh"
PY=$ROOT/.venv/bin/python
LOG=$ROOT/logs/chain_test.log
STAMP=${CHAIN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}
TD=$ROOT/runs/${STAMP}_test
DEVWIN=$ROOT/runs/20261115_051645_run2_dev
SCALE=$ROOT/runs/20261115_055836_scale
LORAV2=$ROOT/runs/20261116_082056_lora_v2
SENS=$ROOT/runs/${STAMP}_dev_sens
NDT=$ROOT/runs/${STAMP}_dev_ndt
JUD=$ROOT/runs/${STAMP}_judge
ABL=$ROOT/runs/${STAMP}_dev_ablations
mkdir -p "$ROOT/logs" "$ROOT/logs/chain_test_steps"
echo "$TD" > "$ROOT/logs/chain_test_dir.txt"
echo "$STAMP" > "$ROOT/logs/chain_test_stamp.txt"

step() {  # step <name> <cmd...> ; stdout/stderr -> logs/chain_test_steps/<name>.log ; returns rc
  local name=$1; shift
  echo "STEP_START $name $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  local t0=$(date +%s)
  "$@" > "$ROOT/logs/chain_test_steps/$name.log" 2>&1
  local rc=$?
  echo "STEP_END $name rc=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  if [ $rc -ne 0 ]; then echo "STEP_FAILED $name rc=$rc" >> "$LOG"; fi
  "$PY" "$ROOT/src/write_status_test.py" --stamp "$STAMP" > /dev/null 2>&1
  return $rc
}
skip() { echo "STEP_SKIPPED $1 reason=$2 $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"; }
gpu_wait() {  # never launch next to another compute process; wait and log instead
  local n=0
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do
    if [ $((n % 10)) -eq 0 ]; then
      echo "GPU_BUSY before $1 $(date -u +%Y-%m-%dT%H:%M:%SZ): $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')" >> "$LOG"
    fi
    n=$((n + 1)); sleep 60
  done
}

echo "CHAIN_START $(date -u +%Y-%m-%dT%H:%M:%SZ) stamp=$STAMP test_dir=$TD pid=$$" >> "$LOG"
TEST_OK=1

# ---------------------------------------------------------------- TEST part (once)
if ! step t00_guard "$PY" "$ROOT/src/test_guard.py" --check; then
  TEST_OK=0; echo "TEST_STOPPED guard_failed $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
fi
if [ $TEST_OK -eq 1 ]; then
  sha256sum "$ROOT/TEST_PREREG.md" "$ROOT/TEST_PREREG.sha256" "$ROOT/TEST_PREREG_SRC.sha256" >> "$LOG"
  if ! step t01_windows "$PY" "$ROOT/src/build_windows.py" --config "$ROOT/configs/test_windows.yaml" --out "$TD/windows" --locked-test; then
    TEST_OK=0; echo "TEST_STOPPED windows_failed" >> "$LOG"
  fi
fi
if [ $TEST_OK -eq 1 ]; then
  cp -p "$ROOT/TEST_PREREG.md" "$ROOT/TEST_PREREG.sha256" "$ROOT/TEST_PREREG_SRC.sha256" "$ROOT/src/chain_test.sh" "$TD/"
  step t02_detector_eval_test "$PY" "$ROOT/src/detector_eval_split.py" --windows "$TD/windows" --dets oracle robust_z lstm_telemanom --out "$TD" --tag detector_eval_test
  gpu_wait t10_primary_prompted
  if ! step t10_primary_prompted "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/test_prompted.yaml" --reuse-run "$TD/windows" \
       --out-dir "$TD/prompted" --name test_prompted --locked-test --models Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct; then
    TEST_OK=0; echo "TEST_STOPPED t10_failed (no automatic re-run)" >> "$LOG"
  fi
fi
if [ $TEST_OK -eq 1 ]; then
  gpu_wait t11_primary_lora
  if ! step t11_primary_lora "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/test_lora.yaml" --reuse-run "$TD/windows" \
       --out-dir "$TD/lora" --name test_lora --locked-test --models Qwen2.5-3B-Instruct-lora-sft-v2 Qwen2.5-7B-Instruct-lora-sft-v2; then
    TEST_OK=0; echo "TEST_STOPPED t11_failed (no automatic re-run)" >> "$LOG"
  fi
fi
if [ $TEST_OK -eq 1 ]; then
  gpu_wait t12_secondary_prompted
  if ! step t12_secondary_prompted "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/test_prompted.yaml" --reuse-run "$TD/windows" \
       --out-dir "$TD/prompted" --name test_prompted --locked-test --models Qwen3-8B Qwen2.5-14B-Instruct Qwen3-14B Qwen2.5-32B-Instruct; then
    TEST_OK=0; echo "TEST_STOPPED t12_failed (no automatic re-run)" >> "$LOG"
  fi
else
  skip t11_primary_lora_or_t12 "test_stopped_earlier"
fi
# scoring of whatever exists (no generation)
if [ -d "$TD/prompted" ]; then step t20_agg_prompted "$PY" "$ROOT/src/aggregate_seeds.py" --run "$TD/prompted"; fi
if [ -d "$TD/lora" ]; then step t21_agg_lora "$PY" "$ROOT/src/aggregate_seeds.py" --run "$TD/lora"; fi
if [ -d "$TD/prompted" ]; then
  step t22_test_verdict "$PY" "$ROOT/src/test_verdict.py" --prompted "$TD/prompted" --lora "$TD/lora" \
    --events "$TD/windows/events_used.json" --out "$TD" --prefix TEST
  step t23_test_ablations "$PY" "$ROOT/src/ablations.py" --prompted "$TD/prompted" --out "$TD" --tag TEST
fi
echo "TEST_PART_DONE test_ok=$TEST_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"

# ---------------------------------------------------------------- DEV extras (never stop the chain)
step e01_dev_ablations "$PY" "$ROOT/src/ablations.py" --prompted "$SCALE:lstm_telemanom=lstm_static" --out "$ABL" --tag DEV
gpu_wait e02_dev_sensitivity
step e02_dev_sensitivity "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/dev_sensitivity.yaml" --reuse-run "$DEVWIN" \
  --out-dir "$SENS" --name dev_sens
step e03_dev_sens_agg "$PY" "$ROOT/src/aggregate_seeds.py" --run "$SENS"
step e04_dev_sens_det "$PY" "$ROOT/src/detector_eval_split.py" --windows "$DEVWIN" --out "$SENS" --tag detector_eval_sens \
  --dets robust_z@thr=3.0 robust_z@thr=4.0 robust_z robust_z@thr=6.0 robust_z@thr=7.0 lstm_telemanom lstm_telemanom@smoothing_span=10 \
  lstm_telemanom@smoothing_span=30 lstm_telemanom@smoothing_span=105 lstm_telemanom@p=0.05 lstm_telemanom@p=0.3
step e05_dev_det_main "$PY" "$ROOT/src/detector_eval_split.py" --windows "$DEVWIN" --out "$SENS" --tag detector_eval_main \
  --dets oracle robust_z lstm_telemanom lstm_static
# LLM judge: DEV sample (scale run + LoRA v2) and the pre-registered TEST sample (if test outputs exist)
mkdir -p "$JUD"
step e06_judge_sample_dev "$PY" "$ROOT/src/judge.py" sample --runs "$SCALE:lstm_telemanom=lstm_static" "$LORAV2:lstm_telemanom=lstm_static" \
  --windows "$DEVWIN" --n 200 --seed 20261118 --out "$JUD/dev_sample.jsonl"
if [ -d "$TD/prompted" ]; then
  step e07_judge_sample_test "$PY" "$ROOT/src/judge.py" sample --runs "$TD/prompted" "$TD/lora" --windows "$TD/windows" --n 200 \
    --seed 20261119 --out "$JUD/test_sample.jsonl"
fi
for SP in dev test; do
  if [ -s "$JUD/${SP}_sample.jsonl" ]; then
    gpu_wait e08_judge_$SP
    step e08_judge_$SP "$PY" "$ROOT/src/judge.py" judge --sample "$JUD/${SP}_sample.jsonl" --model "$ROOT/models/Qwen3-32B" --out "$JUD/${SP}_judged.jsonl"
    step e09_judge_stats_$SP "$PY" "$ROOT/src/judge.py" stats --judged "$JUD/${SP}_judged.jsonl" --out "$JUD"
  else
    skip e08_judge_$SP "no_sample"
  fi
done
# DEV re-run with the faithful Telemanom NDT detector (primary models first)
gpu_wait e10_dev_ndt_primary
step e10_dev_ndt_primary "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/dev_ndt.yaml" --reuse-run "$DEVWIN" --out-dir "$NDT" \
  --name dev_ndt --models Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct Qwen2.5-3B-Instruct-lora-sft-v2 Qwen2.5-7B-Instruct-lora-sft-v2
step e11_dev_ndt_agg "$PY" "$ROOT/src/aggregate_seeds.py" --run "$NDT"
step e12_dev_verdict "$PY" "$ROOT/src/test_verdict.py" --prompted "$SCALE:lstm_telemanom=lstm_static" "$NDT" \
  --lora "$LORAV2:lstm_telemanom=lstm_static" --events "$DEVWIN/events_used.json" --out "$NDT" --prefix DEV
step e13_paper_pkg "$PY" "$ROOT/src/make_paper_pkg.py" --test-dir "$TD" --dev-verdict "$NDT/dev_verdict.json" --sens-dir "$SENS" --judge-dir "$JUD"
step e14_status "$PY" "$ROOT/src/write_status_test.py" --stamp "$STAMP"
# secondary models on DEV with NDT (long), then refresh verdict / package / status
gpu_wait e15_dev_ndt_secondary
step e15_dev_ndt_secondary "$PY" "$ROOT/src/run_scale.py" --config "$ROOT/configs/dev_ndt.yaml" --reuse-run "$DEVWIN" --out-dir "$NDT" \
  --name dev_ndt --models Qwen3-8B Qwen2.5-14B-Instruct Qwen3-14B Qwen2.5-32B-Instruct
step e16_dev_ndt_agg2 "$PY" "$ROOT/src/aggregate_seeds.py" --run "$NDT"
step e17_dev_verdict2 "$PY" "$ROOT/src/test_verdict.py" --prompted "$SCALE:lstm_telemanom=lstm_static" "$NDT" \
  --lora "$LORAV2:lstm_telemanom=lstm_static" --events "$DEVWIN/events_used.json" --out "$NDT" --prefix DEV
step e18_paper_pkg2 "$PY" "$ROOT/src/make_paper_pkg.py" --test-dir "$TD" --dev-verdict "$NDT/dev_verdict.json" --sens-dir "$SENS" --judge-dir "$JUD"
echo "CHAIN_END $(date -u +%Y-%m-%dT%H:%M:%SZ) test_ok=$TEST_OK" >> "$LOG"
step e19_status "$PY" "$ROOT/src/write_status_test.py" --stamp "$STAMP"
