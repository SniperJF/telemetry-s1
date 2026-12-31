#!/bin/bash
cd "$(dirname "$0")/.."   # release root
S=code/src; A=inputs/telemetry_s1_ablations_20261215/work/runs
TE=$A/20261215_posthoc_test_windows/w/events_used.json; TW=$A/20261215_posthoc_test_windows/w/windows.pkl; TT=$A/abl_test/evidence_tables.json
DE=inputs/telemetry_s1_repro_20261123/proj/runs/20261123_devcheck_windows/w/events_used.json
DW=inputs/telemetry_s1_repro_20261123/proj/runs/20261123_devcheck_windows/w/windows.pkl; DT=$A/abl_dev/evidence_tables.json
date; echo "=== frozen test"
venv/bin/python kill_test/frozen_eval.py --src $S --run work/regen_test --events $TE --windows $TW --out work/frozen_regen_test.json
echo "=== strict test"
venv/bin/python kill_test/strict_scorer.py --src $S --run work/regen_test --events $TE --windows $TW --tables $TT --out work/strict_regen_test.json
echo "=== frozen dev"
venv/bin/python kill_test/frozen_eval.py --src $S --run work/regen_dev --events $DE --windows $DW --out work/frozen_regen_dev.json
echo "=== strict dev"
venv/bin/python kill_test/strict_scorer.py --src $S --run work/regen_dev --events $DE --windows $DW --tables $DT --out work/strict_regen_dev.json
date; echo ALLDONE
