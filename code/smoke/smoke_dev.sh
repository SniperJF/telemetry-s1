#!/usr/bin/env bash
# DEV-only smoke of every new script (never the locked test). Writes runs/<ts>_smoke_*.
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/ (override with ROOT=...)
cd "$ROOT" || exit 1
. "$ROOT/vllm_env.sh"
PY=$ROOT/.venv/bin/python
SM=$ROOT/runs/$(date -u +%Y%m%d_%H%M%S)_smoke_dev
mkdir -p "$SM/cfg"
echo "$SM" > logs/smoke_dev_dir.txt
s() { local n=$1; shift; local t0=$(date +%s); "$@" > "$SM/$n.log" 2>&1; echo "SMOKE $n rc=$? wall_s=$(( $(date +%s)-t0 ))" | tee -a "$SM/SMOKE.log"; }
# guard refusal path (no TEST_PREREG yet): must fail and must not create anything
s g0_guard_check $PY src/test_guard.py --check
s g1_test_windows_refused $PY src/build_windows.py --config configs/test_windows.yaml --out "$ROOT/runs/zz_guardprobe_test/windows" --locked-test
ls -d "$ROOT/runs/zz_guardprobe_test" >> "$SM/SMOKE.log" 2>&1 && echo "GUARD PROBE CREATED A DIR (BAD)" >> "$SM/SMOKE.log" || echo "guard probe dir not created (good)" >> "$SM/SMOKE.log"
# dev configs derived from the test configs
sed -e 's/^split: test/split: dev/' -e 's/seed: 3000/seed: 1000/' configs/test_windows.yaml > "$SM/cfg/win.yaml"
sed -e 's/^split: test/split: dev/' -e 's/^n_samples: 8/n_samples: 2/' -e 's/^llm_seeds: \[0, 1, 2\]/llm_seeds: [0]/' configs/test_prompted.yaml > "$SM/cfg/prompted.yaml"
sed -e 's/^split: test/split: dev/' -e 's/^n_samples: 8/n_samples: 2/' -e 's/^llm_seeds: \[0, 1, 2\]/llm_seeds: [0]/' configs/test_lora.yaml > "$SM/cfg/lora.yaml"
sed -e 's/^n_samples: 8/n_samples: 2/' -e 's/^llm_seeds: \[0, 1, 2\]/llm_seeds: [0]/' configs/dev_sensitivity.yaml > "$SM/cfg/sens.yaml"
s a1_windows $PY src/build_windows.py --config "$SM/cfg/win.yaml" --out "$SM/windows" --max-per-dataset 3
s a2_det_eval $PY src/detector_eval_split.py --windows "$SM/windows" --dets oracle robust_z lstm_telemanom lstm_static --out "$SM" --tag detector_eval_smoke
s a3_prompted $PY src/run_scale.py --config "$SM/cfg/prompted.yaml" --reuse-run "$SM/windows" --out-dir "$SM/prompted" --name smoke_dev --models Qwen2.5-3B-Instruct
s a4_lora $PY src/run_scale.py --config "$SM/cfg/lora.yaml" --reuse-run "$SM/windows" --out-dir "$SM/lora" --name smoke_dev --models Qwen2.5-3B-Instruct-lora-sft-v2
s a5_rerun_skip $PY src/run_scale.py --config "$SM/cfg/prompted.yaml" --reuse-run "$SM/windows" --out-dir "$SM/prompted" --name smoke_dev --models Qwen2.5-3B-Instruct
s a6_agg_p $PY src/aggregate_seeds.py --run "$SM/prompted"
s a7_agg_l $PY src/aggregate_seeds.py --run "$SM/lora"
s a8_verdict $PY src/test_verdict.py --prompted "$SM/prompted" --lora "$SM/lora" --events "$SM/windows/events_used.json" --out "$SM" --prefix SMOKE
s a9_ablations $PY src/ablations.py --prompted "$SM/prompted" --out "$SM" --tag SMOKE
s b1_sens $PY src/run_scale.py --config "$SM/cfg/sens.yaml" --reuse-run "$SM/windows" --out-dir "$SM/sens" --name smoke_dev --models Qwen2.5-7B-Instruct
s b2_sens_agg $PY src/aggregate_seeds.py --run "$SM/sens"
s b3_sens_det $PY src/detector_eval_split.py --windows "$SM/windows" --out "$SM/sens" --tag detector_eval_sens --dets robust_z@thr=3.0 robust_z lstm_telemanom lstm_telemanom@smoothing_span=30 lstm_telemanom@p=0.3
s b4_sens_detmain $PY src/detector_eval_split.py --windows "$SM/windows" --out "$SM/sens" --tag detector_eval_main --dets oracle robust_z lstm_telemanom lstm_static
s c1_judge_sample $PY src/judge.py sample --runs "$SM/prompted" "$SM/lora" --windows "$SM/windows" --n 12 --seed 1 --out "$SM/judge/dev_sample.jsonl"
s c2_judge $PY src/judge.py judge --sample "$SM/judge/dev_sample.jsonl" --model "$ROOT/models/Qwen3-32B" --out "$SM/judge/dev_judged.jsonl"
s c3_judge_stats $PY src/judge.py stats --judged "$SM/judge/dev_judged.jsonl" --out "$SM/judge"
s d1_pkg $PY src/make_paper_pkg.py --test-dir "$SM" --test-verdict "$SM/smoke_verdict.json" --dev-verdict "$SM/smoke_verdict.json" --sens-dir "$SM/sens" --judge-dir "$SM/judge" --out "$SM/paper_pkg_smoke"
echo SMOKE_DONE >> "$SM/SMOKE.log"
