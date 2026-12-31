#!/bin/bash
# the authors 2026-12-30, round 5: 7B LoRA (table_cite+abstain) per-claim records + row features on dev and test (CPU, the GPU server)
set -u
cd "$(dirname "$0")/.."   # release root
K=${TS1_INPUTS_ROOT:-inputs}; P="${PYTHON:-python3}"; S=code/src; KT=kill_test
I=$K/inputs/telemetry_s1_repro_20261123/proj/runs; DW=$I/20261123_devcheck_windows/w; DR=$I/20261123_devcheck_7B
A=$K/inputs/telemetry_s1_ablations_20261215/work/runs; TW=$A/20261215_posthoc_test_windows/w; TT=$A/abl_test/evidence_tables.json
M=Qwen2.5-7B-Instruct-lora-sft-v2-retrain
O=r5; mkdir -p $O; rm -f $O/DONE $O/FAILED
run() { "$@" >> $O/log.txt 2>&1 || echo "FAILED: $*" >> $O/FAILED; }
md5sum $DR/evidence_tables.json $A/abl_dev/evidence_tables.json >> $O/log.txt
( run $P analysis/lora_claims.py --src $S --kt $KT --run $DR --events $DW/events_used.json --windows $DW/windows.pkl --tables $DR/evidence_tables.json --model $M --cond table_cite+abstain --out $O/lora_dev_claims.jsonl
  run $P analysis/ranker_feats.py --claims $O/lora_dev_claims.jsonl --tables $DR/evidence_tables.json --events $DW/events_used.json --out $O/feat_dev_lora7.jsonl ) &
( run $P analysis/lora_claims.py --src $S --kt $KT --run $K/work/regen_test --events $TW/events_used.json --windows $TW/windows.pkl --tables $TT --model $M --cond table_cite+abstain --out $O/lora_test_claims.jsonl
  run $P analysis/ranker_feats.py --claims $O/lora_test_claims.jsonl --tables $TT --events $TW/events_used.json --out $O/feat_test_lora7.jsonl ) &
wait
touch $O/DONE
