#!/bin/bash
# the authors 2026-12-30, round 4: development-split script outputs + per-claim scores + gold-free row features (CPU, the GPU server)
set -u
cd "$(dirname "$0")/.."   # release root
K=${TS1_INPUTS_ROOT:-inputs}; P="${PYTHON:-python3}"; S=code/src; KT=kill_test
DW=$K/inputs/telemetry_s1_repro_20261123/proj/runs/20261123_devcheck_windows/w
DT=$K/inputs/telemetry_s1_ablations_20261215/work/runs/abl_dev/evidence_tables.json
A=$K/inputs/telemetry_s1_ablations_20261215/work/runs; TW=$A/20261215_posthoc_test_windows/w; TT=$A/abl_test/evidence_tables.json
O=r4; mkdir -p $O; rm -f $O/DONE $O/FAILED
run() { "$@" >> $O/log.txt 2>&1 || echo "FAILED: $*" >> $O/FAILED; }
run $P analysis/gen_plain.py --src $S --kt $KT --events $DW/events_used.json --tables $DT --out $O/dev_plain
for v in k4 sign; do run $P analysis/filtered_script.py gen --src $S --config work/filter_config_$v.json --events $DW/events_used.json --windows $DW/windows.pkl --tables $DT --out $O/dev_$v; done
run $P analysis/score_raw.py --src $S --kt $KT --run $O/dev_plain --events $DW/events_used.json --windows $DW/windows.pkl --tables $DT --arm plain --out $O/dev_claims_plain.jsonl
for v in k4 sign; do run $P analysis/score_raw.py --src $S --kt $KT --run $O/dev_$v --events $DW/events_used.json --windows $DW/windows.pkl --tables $DT --arm filt_$v --out $O/dev_claims_filt_$v.jsonl; done
for a in plain filt_k4 filt_sign; do
  run $P analysis/ranker_feats.py --claims $O/dev_claims_$a.jsonl --tables $DT --events $DW/events_used.json --out $O/feat_dev_$a.jsonl
  run $P analysis/ranker_feats.py --claims rescore/my_new/claims_$a.jsonl --tables $TT --events $TW/events_used.json --out $O/feat_test_$a.jsonl
done
touch $O/DONE
