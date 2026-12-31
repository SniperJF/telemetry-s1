#!/usr/bin/env bash
# Analysis-only reproduction of the post-hoc results of the Telemetry S1 paper from the included per-claim files
# and per-event score files (CPU only). Usage: bash reproduce_analysis.sh [OUT_DIR]   (default: repro_out)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=${1:-repro_out}
D=data
rm -rf "$OUT"; mkdir -p "$OUT"/{scores/kt,scores/filt,r3claims,r4/features,r4/rankers,r5/features,r5/rankers,r5b/features,r5b/rankers,r5b/out,results,tables,logs}
W="$OUT"
# 1. unpack inputs
for f in frozen_regen_test frozen_base_test strict_regen_test strict_base_test; do gzip -dc $D/scores/test/$f.json.gz > $W/scores/kt/$f.json; done
for f in $D/scores/filtered/*.json.gz; do b=$(basename "$f" .json.gz); gzip -dc "$f" > $W/scores/filt/$b.json; done
for f in $D/matched_yield/*.jsonl.gz; do gzip -dc "$f" > $W/r3claims/$(basename "$f" .gz); done
for f in $D/round4/features/*.jsonl.gz; do gzip -dc "$f" > $W/r4/features/$(basename "$f" .gz); done
for f in $D/round5/features/*.jsonl.gz; do gzip -dc "$f" > $W/r5/features/$(basename "$f" .gz); done
A1=analysis/matched_yield_analysis1.py
# 2. filtered scripts and Holm correction (Tables: filtered scripts; multiplicity)
$PY analysis/compare.py --work $W/scores/filt --kt $W/scores/kt --variants primary,k4,sign --outdir $W/results > $W/logs/compare.log 2>&1
$PY analysis/holm.py --kt $W/scores/kt --out $W/results/holm_24_per_scorer.json > $W/logs/holm.log 2>&1
# 3. matched-yield analysis 1 and matched-yield control (Table: matched-yield control)
$PY $A1 $W/results/analysis1_matched_yield.json > $W/logs/analysis1.log 2>&1
$PY analysis/matched_yield_control.py $A1 $W/r3claims $W/results/analysis1_matched_yield.json $W/results/matched_yield > $W/logs/matched_yield_control.log 2>&1
# 4. script rankers (round 4) and model rankers (round 5), fitted on development only
$PY analysis/r4_rankers.py $W/r4/features $W/r4/rankers > $W/logs/r4_rankers.log 2>&1
$PY analysis/r5_rankers.py $W/r5/features $W/r5/rankers > $W/logs/r5_rankers.log 2>&1
# 5. round 4 and round 5 matched-yield controls, stratified bootstraps
$PY analysis/r4_control.py $A1 $D/per_claim $W/r3claims $W/r4/rankers $W/r4/out > $W/logs/r4_control.log 2>&1
$PY analysis/r4_fullout.py $A1 $D/per_claim $W/r4/out/r4_fullout_stratified.json > $W/logs/r4_fullout.log 2>&1
$PY analysis/r5_control.py $A1 $D/per_claim $W/r4/rankers $W/r5/rankers $W/r5/out > $W/logs/r5_control.log 2>&1
# 6. tables and figure
$PY analysis/r4_tables.py $W $W/tables > $W/logs/r4_tables.log 2>&1
mkdir -p $W/r5 && $PY analysis/r5_tables.py $W r5 r5 > $W/logs/r5_tables.log 2>&1
$PY analysis/r5_figure.py $W/r5/out $W/tables/fig_r5_round5_superseded > $W/logs/r5_figure.log 2>&1
# 6b. round 5b (supersedes round 5): the LoRA dev "Telemanom" rows of round 5 were lstm_static; the LoRA rankers are
# refitted on development features whose Telemanom rows come from the Dec 15 ablation dev run (real lstm_telemanom).
# Dev features: round-5 oracle and robust z rows + abl_dev lstm_telemanom rows. Test features: unchanged from round 5.
$PY - $W/r5/features $D/round5b/features $W/r5b/features > $W/logs/r5b_features.log 2>&1 <<'PYEOF'
import gzip, json, shutil, sys
r5, b, out = sys.argv[1:4]
keep = [l for l in open(f"{r5}/feat_dev_lora7.jsonl") if json.loads(l)["detector"] in ("oracle", "robust_z")]
tele = [l for l in gzip.open(f"{b}/feat_abldev_lora7.jsonl.gz", "rt") if json.loads(l)["detector"] == "lstm_telemanom"]
open(f"{out}/feat_dev_lora7.jsonl", "w").writelines(keep + tele)
shutil.copy(f"{r5}/feat_test_lora7.jsonl", f"{out}/feat_test_lora7.jsonl")
print("dev rows", len(keep), "+", len(tele))
PYEOF
$PY analysis/r5_rankers.py $W/r5b/features $W/r5b/rankers > $W/logs/r5b_rankers.log 2>&1
$PY analysis/r5_control.py $A1 $D/per_claim $W/r4/rankers $W/r5b/rankers $W/r5b/out > $W/logs/r5b_control.log 2>&1
$PY analysis/r5_tables.py $W r5b r5b > $W/logs/r5b_tables.log 2>&1
$PY analysis/r5b_tables.py $W r5b r5b > $W/logs/r5b_tables2.log 2>&1
$PY analysis/r5_figure.py $W/r5b/out $W/tables/fig_r5_precision_coverage_vs_yield > $W/logs/r5b_figure.log 2>&1
# 7. coverage definitions and onset-only rescore comparison
$PY analysis/analysis3_coverage.py $W/results/analysis3_coverage.json > $W/logs/analysis3.log 2>&1
$PY analysis/analysis2_compare.py $D/scores/onset_only/strict_regen_test_onsetok.json.gz $W/results/analysis2_onsetok.json > $W/logs/analysis2.log 2>&1
echo ANALYSIS_DONE "$OUT"
