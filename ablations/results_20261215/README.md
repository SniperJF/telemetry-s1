# Telemetry S1 revision ablations, Dec 15, 2026 (POSTHOC_NOT_LOCKED_TEST; deviations for Appendix L)

Citation-isolation ablations for the Telemetry S1 revision: conditions `table_cite`, `table_nocite`,
`free_loc`, `free_text`, each with and without `+abstain`, detectors `oracle`, `robust_z`, `lstm_telemanom`,
4 models (Qwen2.5-3B/7B-Instruct, base and lora-sft-v2-retrain) x seeds 0, 1, 2.

**These are post-hoc deviations.** The test windows were rebuilt post hoc
(`ablations/build_test_windows_posthoc.py`, marker `POSTHOC_NOT_LOCKED_TEST`); they are not the locked test
split. The protocol was frozen on dev before any test-arm generation (see `FREEZE.md`, freeze commit
`8846378` on this branch). Ablations are compared only with the regenerated anchors, never with the
published Table 1. Report these results as Appendix L deviations.

## Protocol order (all on GPU 0 of the GPU server, Dec 15, 2026)
smoke -> dev ablations (12/12 model x seed rc=0) -> freeze (`FREEZE.md`) -> test anchors regenerated
(`table_cite`, `free_text`) and compared with published v0.6.3 (`test/ANCHORS_MATCH`: PASS, 28 primary cells,
0 failures) -> test ablations (`table_nocite`, `free_loc`), run once (12/12 rc=0).

## Files
Top level
- `FREEZE.md` - freeze record: sha256 of runners, chains, scorer, configs, prompts/evidence; dev aggregate sha256.
- `GPU_HOURS.log` - start/end timestamps (UTC) of every GPU job.
- `logs/FREEZE_OK` - records freeze commit 8846378.
- `logs/PAUSE_20261215.txt` - note on the dev pause at 01:35 PT (GPU 0 given to the authors); the dev run was restarted at 02:00 PT.
- `extract_rows.py` - derives the `per_model/` row files from the runners' `indep_sum_*.json` summaries.
- `SOURCE_SHA256SUMS.txt` - sha256 of the `indep_sum_*.json` (and `malformed_*.json`) source files.
- `SHA256SUMS.txt` - sha256 of every committed file in this folder.

`test/` (post-hoc test windows)
- `ablation_agg.md` / `.json` - test aggregate over all anchors + ablation arms: levels per model x condition x detector
  (pooled event bootstrap, B=2000, seed 0, seeds averaged per event) and paired differences
  A (table_nocite - table_cite), B (free_loc - free_text), anchor (table_cite - free_text), B2 (free_loc - table_cite).
- `anchors_agg.md` / `.json` - aggregate of the regenerated test anchors only.
- `anchors_vs_published.md` / `.json` - regenerated anchors vs published `results/main_test.csv`.
- `ANCHORS_MATCH` - anchor check result (PASS).
- `config.yaml` - run config copy from the GPU server `runs/abl_test/`.
- `GEN_WALL.log` - per model x seed generation wall time.
- `test_anchors_status.txt`, `test_ablations_status.txt`, `TEST_anchors_DONE`, `TEST_ablations_DONE` - chain status.

`dev/` (dev windows)
- `ablation_agg.md` / `.json` - dev aggregate (sha256 of the .md matches the value recorded in `FREEZE.md`).
- `config.yaml`, `GEN_WALL.log`, `dev_status.txt`, `DEV_DONE` - dev run config, timings and status.

`test/per_model/` and `dev/per_model/` - per-model / per-seed / per-condition / per-detector score rows behind the aggregates
- `per_model_seed_rows.csv` / `.json` - one row per model x seed x arm x condition x detector: the summary-level
  metrics from that run's `indep_sum_<model>_seed<k>[_anchors|_ablations].json` (means with the scorer's own CIs,
  n_events, AURC, malformed-citation counts). Test: 240 rows; dev: 312 rows.
- `per_event_rows.csv.gz` - per-event metric values (event_id plus claim_precision, channel_acc, iou, direction_acc,
  claims_per_event, unsupported_root_cause_per_event) for every model x seed x condition x detector. These are the
  values `ablations/aggregate_ablation.py` bootstraps. Checked: rebuilding `indep_sum`-shaped inputs from this file and
  rerunning the frozen `ablations/aggregate_ablation.py` reproduces `ablation_agg.json` `levels` and `paired`
  exactly, for both test and dev.

## Scripts that produced these files (this branch, `ablations/`)
- Generation + frozen-scorer summaries (`indep_sum_*.json`, `malformed_*.json`): `ablations/run_ablation_dev.py` (dev;
  the GPU server `code/run_ablation.py`) and `ablations/run_ablation.py` (test arms; the GPU server `code/run_ablation_arms.py`),
  scoring with the frozen official scorer `code/src/clustered_score.py` (`summarise_clustered`).
- Chains: `ablations/smoke.sh`, `ablations/dev_chain.sh`, `ablations/test_chain.sh` (ARM=anchors|ablations).
- Aggregates: `ablations/aggregate_ablation.py`. Anchor comparison: `ablations/compare_anchors.py`.
- Post-hoc test windows: `ablations/build_test_windows_posthoc.py`.
- Script sha256 values are listed in `FREEZE.md` and match this branch at 8846378.

## H200-hours (the GPU server GPU 0, Dec 15, 2026; from GPU_HOURS.log)
smoke 0.06 (incl. one failed first smoke), dev 5.65 (incl. 0.46 lost to the pause), anchors 2.08,
test ablations 3.52; total 11.31 H200-hours.

## Not committed
Model outputs (`raw_*.jsonl`, `claims_*.jsonl`), prompts and evidence tables, the post-hoc windows, and
`malformed_*.json` (small, but their example lists include event timestamps and channels from the ESA-ADB data).
The `indep_sum_*.json` files (1.0-2.6 MB each, ~61 MB total) are kept on the GPU server; their content is reproduced in
derived form under `per_model/` (sha256 in `SOURCE_SHA256SUMS.txt`).
No per-claim judge rerun on the regenerated anchors exists as of this commit.
