#!/bin/bash
# the authors 2026-12-30, round 4 minor: strict-scorer SENSITIVITY with a stated-lag check (kill_test/strict_scorer_lagcheck.py).
set -u
cd "$(dirname "$0")/.."   # release root
K=${TS1_INPUTS_ROOT:-inputs}; P="${PYTHON:-python3}"; S=code/src
A=$K/inputs/telemetry_s1_ablations_20261215/work/runs; T=$A/20261215_posthoc_test_windows/w; TT=$A/abl_test/evidence_tables.json
O=r4lag; mkdir -p $O/kt $O/work $O/my $O/ktdir; rm -f $O/DONE $O/FAILED
cp kill_test/strict_scorer_lagcheck.py $O/ktdir/strict_scorer.py
run() { "$@" >> $O/log.txt 2>&1 || echo "FAILED: $*" >> $O/FAILED; }
SC="$P $O/ktdir/strict_scorer.py --src $S --events $T/events_used.json --windows $T/windows.pkl --tables $TT"
( run $SC --run $K/work/regen_test --out $O/kt/strict_regen_test.json ) &
( run $SC --run $K/work/base_test --out $O/kt/strict_base_test.json
  for v in primary k4 sign; do run $SC --run work/filt_test_$v --out $O/work/strict_filt_test_$v.json; done
  for v in k4 sign; do run $P analysis/score_raw.py --src $S --kt $O/ktdir --run work/filt_test_$v --events $T/events_used.json --windows $T/windows.pkl --tables $TT --arm filt_$v --out $O/my/claims_filt_$v.jsonl; done
  run $P analysis/score_raw.py --src $S --kt $O/ktdir --run $K/work/base_test --events $T/events_used.json --windows $T/windows.pkl --tables $TT --arm plain --out $O/my/claims_plain.jsonl ) &
wait
for f in frozen_regen_test.json frozen_base_test.json; do ln -sf $K/work/$f $O/kt/$f; done
for v in primary k4 sign; do ln -sf ./work/frozen_filt_test_$v.json $O/work/frozen_filt_test_$v.json; done
run $P analysis/compare.py --work $O/work --kt $O/kt --variants primary,k4,sign --outdir $O/results
run $P analysis/holm.py --kt $O/kt --out $O/results/holm_24_per_scorer.json
touch $O/DONE
