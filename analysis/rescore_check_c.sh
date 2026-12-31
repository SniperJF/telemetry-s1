#!/bin/bash
# the authors 2026-12-30: check (c) order-fix rescoring (CPU, the GPU server). Writes a FAILED marker on any error.
set -u
cd "$(dirname "$0")/.."   # release root
K=${TS1_INPUTS_ROOT:-inputs}; P="${PYTHON:-python3}"
A=$K/inputs/telemetry_s1_ablations_20261215/work/runs
T=$A/20261215_posthoc_test_windows/w
S=code/src
mkdir -p rescore && rm -f rescore/DONE rescore/FAILED
run() { "$@" >> rescore/log.txt 2>&1 || { echo "FAILED: $*" >> rescore/FAILED; }; }
(
 run $P kt_precap/strict_scorer.py --src $S --run $K/work/regen_test --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --out rescore/strict_regen_test_precap.json
 run $P kt_precap/strict_scorer.py --src $S --run $K/work/base_test --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --out rescore/strict_base_test_precap.json
) &
(
 run $P kill_test/strict_scorer.py --src $S --run $K/work/regen_test --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --out rescore/strict_regen_test_new.json
 run $P kill_test/strict_scorer.py --src $S --run $K/work/base_test --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --out rescore/strict_base_test_new.json
 for v in primary k1 k2 k3 k4 sign; do run $P kill_test/strict_scorer.py --src $S --run work/filt_test_$v --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --out rescore/strict_filt_test_${v}_new.json; done
 mkdir -p rescore/my_new
 for v in k1 k2 k3 k4 sign; do run $P analysis/score_raw.py --src $S --kt kill_test --run work/filt_test_$v --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --arm filt_$v --out rescore/my_new/claims_filt_$v.jsonl; done
 run $P analysis/score_raw.py --src $S --kt kill_test --run $K/work/base_test --events $T/events_used.json --windows $T/windows.pkl --tables $A/abl_test/evidence_tables.json --arm plain --out rescore/my_new/claims_plain.jsonl
 run $P analysis/tr_flip_examples.py --src $S --old kt_6db6842 --new kill_test --run $K/work/regen_test --windows $T/windows.pkl --out rescore/tr_flips.json
) &
wait
touch rescore/DONE
