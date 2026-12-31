#!/bin/bash
# the authors 2026-12-30: rebuild comparisons from the check-(c)-fixed strict scores (the GPU server, CPU). Frozen (fixed-scorer)
# inputs are unchanged and symlinked; only strict_*.json are new.
set -eu
cd "$(dirname "$0")/.."   # release root
K=${TS1_KT_WORK:-work/kt}; P="${PYTHON:-python3}"
for tag in new precap; do
  mkdir -p rescore/kt_$tag
  for f in frozen_regen_test.json frozen_base_test.json; do ln -sf $K/$f rescore/kt_$tag/$f; done
  ln -sf ../strict_regen_test_$tag.json rescore/kt_$tag/strict_regen_test.json
  ln -sf ../strict_base_test_$tag.json rescore/kt_$tag/strict_base_test.json
done
mkdir -p rescore/work_new
for v in primary k1 k2 k3 k4 sign; do
  ln -sf ./work/frozen_filt_test_$v.json rescore/work_new/frozen_filt_test_$v.json 2>/dev/null || true
  ln -sf ../strict_filt_test_${v}_new.json rescore/work_new/strict_filt_test_$v.json
done
$P analysis/compare.py --work rescore/work_new --kt rescore/kt_new --variants primary,k4,sign --outdir rescore/results_new > rescore/compare_new.log 2>&1
$P analysis/holm.py --kt rescore/kt_new --out rescore/results_new/holm_24_per_scorer.json > rescore/holm_new.log 2>&1
$P analysis/holm.py --kt rescore/kt_precap --out rescore/results_new/holm_24_per_scorer_precap.json > rescore/holm_precap.log 2>&1
echo POSTDONE
