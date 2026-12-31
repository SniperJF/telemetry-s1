# Release notes

This release was prepared from the project's working files for public distribution. No result, number or
protocol text was changed. The changes below only remove machine-specific paths and internal labels, or make
paths relative so the code runs from any checkout.

## Frozen files

prereg/TEST_PREREG.md is byte-identical to the frozen file: sha256
247250104f3ee1230f9b2928cb649e65eceae425191c9bab43c714c37bfd6197, the hash recorded in
prereg/PREREG_DEVIATIONS.md item 17. It contains two mentions of an internal machine label (lines 3
and 134) and, on line 4, the first name of the author who authorized the locked-test run. They were left in
place so that the frozen hash still verifies. The anonymized supplement carries a redacted copy instead (see
below).

Five files listed in the frozen 44-file manifest (prereg/TEST_PREREG_SRC.sha256.reconstructed, reproduced in
section 8 of TEST_PREREG.md) were edited. sha256sum -c of the manifest against code/ therefore reports 39/44
OK and these five as FAILED:

| file | change | sha256 before | sha256 after |
|---|---|---|---|
| code/src/download_models.py | docstring: removed machine labels; ROOT changed from an absolute path to code/models relative to the file | e0c6cd49f2ebf54c9e8d080e2afad01c3398e914d8b40bf1e14ee92405f4f5e4 | 90c924995cefaf214beda8d706ecad3120648d636d90ea763ec6c65dddb2988d |
| code/src/download_judge.py | docstring: removed a machine label; ROOT changed from an absolute path to code/models relative to the file | e98fef0e9c813e2825dd51e02c73059d409ff46da27e526572b337243155dc2c | affebcec507945329473eb0b6ae8d506cb87b546ffb16ae32837e1fe4d1b979c |
| code/src/write_status.py | docstring: absolute status path replaced by the project root; removed a machine label from the status line it writes | 1b9cac3b95567c91fbc5c5e83fcb911b9d6a1a663023e72fde146b0ecbd109e6 | 90ff37484fb84e197f86d7a09d744432195ac50ef655cc99dc2927cfb9811072 |
| code/src/chain_test.sh | comment: removed a machine label; ROOT changed from an absolute path to the directory of the script (overridable) | 43a6c0caa6322b35902d4f8cd4dc27e796c0215f0d35c40046feff1af01d943b | e3f1a442e7c76a2c93b03f9c1264a97bb97fa1debc3b34390cbc3140c7b3c4b0 |
| code/src/write_status_test.py | removed an internal machine label from the status line it writes | 6fdadfaa811dab7a17637c0f88016b6be336d2f8443fcb0c656d75092bb3e69a | 0ceb6377ff61a9fd3a8c72c66f9b9d4fcf326778ebc5454154edab8e5d12ac33 |

## Other files

- Absolute paths and server or machine names in scripts, configs and notes were replaced by relative paths,
  environment variables, or the generic phrase "a GPU server" / "the cloud GPU instance".
- Internal working labels in comments and output keys were replaced by neutral wording ("the authors",
  "the earlier analysis"). In analysis/matched_yield_control.py and data/reference_outputs/matched_yield_control.json
  the key rpb_reproduced was renamed analysis1_reproduced. Two reference files were renamed:
  rpb_analysis1_rescored.json to analysis1_rescored.json, and rpb_analysis1_lag.json to analysis1_lag.json.
- analysis/matched_yield_analysis1.py locates kill_test/ and data/per_claim relative to the working directory
  (override with TS1_KILL_TEST and TS1_RESULTS), because the control scripts execute it as a string.
- analysis/analysis2_compare.py reads .json.gz inputs directly.
- Added for this release: README.md, CITATION.cff, LICENSE, RELEASE_NOTES.md, reproduce_analysis.sh, .gitignore.
- Not included: paper drafts, run logs, GPU seed files, backup and pre-fix copies, virtual environments,
  caches, internal progress notes, raw telemetry, model weights, and the lost adapters and raw generations.

## Round 5b

- Added the round 5b analysis (local commits c3f82f9 and b1ed203 of the working repository): analysis/round5b_prep.sh,
  analysis/r5b_tables.py, the updated analysis/lora_claims.py (new --dets option), analysis/r5_control.py,
  analysis/r5_figure.py and analysis/r5_tables.py, the rebuilt Telemanom development claims and features in
  data/round5b/, and the round 5b reference outputs in data/reference_outputs/round5b/.
- Scrub of these files: internal working names and machine names in comments were replaced by neutral wording, the
  variable named after an internal working label in analysis/r5_control.py was renamed A1, and the absolute working directories in
  analysis/round5b_prep.sh were replaced by paths relative to the release root and the variables PYTHON, INPUTS,
  OUT5B and ABL_DEV.
- analysis/analysis2_compare.py now compares the onset-only rescore with the strict scores from before the
  check (c) order fix (data/scores/onset_only/strict_regen_test_before_check_c_order_fix.json.gz), as the original
  analysis did.
