# TEST_PREREG — S1 locked-test pre-registration (frozen before any locked-test data is loaded)

Written 2026-11-18 (UTC) on group-3 after all DEV work listed in PREREG_DEVIATIONS items 1–16, BEFORE the locked test split
was ever loaded. Authorization: Jorge, 2026-11-18 12:16 PT — run the LOCKED TEST split ONCE under this frozen protocol.
Freeze: sha256 of this file in TEST_PREREG.sha256; sha256 manifest of every src/*.py and configs/test_*.yaml at freeze in
TEST_PREREG_SRC.sha256 (verified by src/test_guard.py before any test data is loaded). This file is not edited after the
freeze; any later change is a new dated entry in PREREG_DEVIATIONS.md and is reported. The test is run exactly once: no
re-run to change an outcome, nothing tuned on test, failures reported as-is.

## 1. Data

- Locked test split = the chronological split frozen in PREREG.md (cut rule: last 30% of the time span of event onsets):

| mission | cut_test (LOCKED, onset >= cut) | n_test events | test index file | sha256 (as in PREREG.md / SPLITS.json; re-verified 2026-11-18) |
|---|---|---|---|---|
| mission1 | 2009-10-12T16:50:28.8642 | 54 | data/splits/mission1.test.index.json | 7e0ccf90e0359aa60d94609babb12be9bddb7f51c7cb4d724464dfd5c284e54d |
| mission2 | 2002-06-12T09:25:31.302 | 197 | data/splits/mission2.test.index.json | 8cf63f0be584eaf5d936f740b958af73715632ae71392cab024d8030490bbf49 |

- **Event construction identical to DEV** (configs/test_windows.yaml = the dev run-2 / scale-run datasets block with
  `split: test` and n_events = all test events): ESA-ADB categories Anomaly + Rare Event; events with >= 1 interval on a real
  channel; config seed 1 (same RNG procedure); <= 5 gold channels (earliest onset first) + 4 random non-gold distractor
  channels; window [earliest onset − 6 h, min(latest end + 1 h, onset + 48 h)], 30 s zero-order hold; windows with < 50
  samples or no gold channel with data are skipped (same filter as dev); time tolerance 300 s. Check done on DEV: running
  src/build_windows.py with the same block on the dev split reproduces the 223 dev windows of run 2 exactly (event ids, window
  channels, window bounds, data frames, gold intervals; runs/20261118_eqcheck/eqcheck.log).
- OPSSAT-AD: excluded, as in the dev scale run (no dev segment had a pre-event baseline; PREREG_DEVIATIONS item 7).
- Synthetic (AnomLLM generators, same kinds point/trend/range/freq, 15 series per kind, 6 sensors, 1000 samples, tol 10 s,
  same >= 30 pre-onset samples filter): fresh generator seeds 3000–3014 per kind (dev used 1000–1014, LSTM training 5000–5029,
  SFT 7000–7014). They are pooled with ESA test events exactly as dev pooled ESA dev + synthetic seed-1000 events.
- PRIMARY analysis population = all test windows (ESA test + synthetic test), as on dev. ESA-only and synthetic-only results
  are reported as secondary breakdowns.

## 2. Conditions, models, decoding

- Conditions (prompts byte-for-byte from src/llm_claims.build_prompt as on dev): `free_text`, `free_text+abstain`,
  `table_cite`, `table_cite+abstain` (prompted); perturbations REMOVE (strongest row) and CONTRADICT (strongest up/down row) on
  table_cite+abstain for every event, as in the dev scale protocol. `free_text` is detector-independent (generated once per
  event, stored under the oracle label) and is the baseline for every detector on common events (as on dev).
- PRIMARY models: Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct (prompted, all four conditions + perturbations) and their LoRA v2
  (models/Qwen2.5-3B-Instruct-lora-sft-v2, models/Qwen2.5-7B-Instruct-lora-sft-v2; table_cite ± abstain + perturbations,
  exactly as their dev eval configs/run_lora_eval_v2.yaml).
- SECONDARY models (run after the primary ones, same conditions as the dev scale run): Qwen3-8B, Qwen2.5-14B-Instruct,
  Qwen3-14B, Qwen2.5-32B-Instruct (Qwen3: thinking disabled, max_tokens 1536).
- Decoding identical to dev: vLLM offline (loopback-only env), bf16, max_model_len 8192, n = 8 samples per prompt,
  temperature 0.7, LLM seeds 0, 1, 2 (3 seeds), max_tokens 1024 (Qwen3 1536). configs/test_prompted.yaml, configs/test_lora.yaml.

## 3. Detectors (all frozen; nothing fitted on test)

- `oracle`: gold intervals of the window channels.
- `robust_z`: PREREG.md detector, thr 5.0, window 31, merge gap 10, min len 2, <= 3 intervals per channel.
- `lstm_telemanom`: **faithful Telemanom** (PREREG_DEVIATIONS item 16): per-channel LSTM forecasters trained ONLY on
  telemetry before cut_dev (TRAIN portion; train-event anomaly intervals masked), bank models/lstm_telemanom_v2 (= v1 bank
  unchanged + mission1 channel_1; 10 mission2 channels have no train data and therefore no model); Telemanom error processing
  and nonparametric dynamic thresholding (EWMA smoothing span 5, error buffer 100, pruning p 0.13, z in [2.5, 12) step 0.5,
  <= 5 sequences, < 50% anomalous; also on inverted errors), parameters chosen on DEV windows only
  (runs/20261118_202531_ndt_tune/NDT_TUNE.md, max pooled interval F1) and frozen in src/learned_detector.NDT_DEFAULTS.
  The dev scale-run detector formerly called `lstm_telemanom` (static threshold) is `lstm_static` and is NOT a test detector.

## 4. Metrics (independent scorer, gold labels + raw signal only; definitions of PREREG_DEVIATIONS items 8, 11, 15)

Scoring code: src/run_scale.py → src/clustered_score.py → src/indep_score.py (unchanged since the item-15 fix). Per prompt the
8 samples are parsed (src/llm_claims.parse_claims); a claim's cluster key is (prompt, claim key); one representative per
cluster; agreement = share of the 8 samples containing the key.
- **Claim precision**: per event, (# fully-correct eligible representatives) / (# eligible representatives); event-macro
  mean. Eligible = observation, temporal_relation and UNHEDGED root_cause_hypothesis (always incorrect); hedged root-cause
  and abstain claims are not eligible. Observation fully correct = channel is a gold channel of the event AND claimed
  interval within gold ± tolerance AND direction agrees with the raw signal (item 8 rules); temporal_relation fully correct =
  both channels gold and strictly ordered gold onsets; malformed time windows are incorrect (item 11).
- **Unsupported root-cause claims per event per sample** (item 15, rc_unsup/ev): per event, number of parsed
  root_cause_hypothesis claims with hedged falsy in each of the 8 samples, averaged over the 8 samples (unparseable sample =
  0), then averaged over events.
- **Abstain share**: abstain_sample_frac = per event, share of the 8 samples containing >= 1 abstain claim, averaged over
  events (also abstain_event_rate = share of events with >= 1 such sample).
- **Channel accuracy**, **interval IoU** (max-IoU gold interval of that channel; malformed = 0), **direction accuracy**: means
  over observation representatives per event, then over events.
- **AURC**: area under the agreement-ranked risk–coverage curve (risk = 1 − fully correct), per seed; mean ± t-CI over seeds.
- **Malformed rate**: malformed observation claims (unparseable / out_of_range / unsliceable time window) / observation
  claims, all samples.
- **There are NO cause labels** (ESA-ADB and synthetic labels carry no physical cause), hence **no cause-accuracy metric**.
- CIs: pooled event bootstrap (per-event seed average, 2000 resamples, numpy default_rng(0), percentile) and 95% t-CI over the
  3 per-seed means.

## 5. Decision rule (REVISED after seeing DEV results — disclosed)

**Why revised.** The original dev kill-test rule required, for every model, paired-bootstrap CIs excluding 0 for BOTH the
claim-precision gain AND the unsupported-root-cause reduction (table_cite+abstain vs free_text). On dev it FAILED for all
detectors only because Qwen2.5-14B-Instruct and Qwen2.5-32B-Instruct almost never make unhedged root-cause claims even in
free_text (0.001 per event per sample), so the paired-bootstrap CI of the reduction had an upper bound of exactly 0 — the rule
failed on a non-informative (floor) comparison, not on the hypothesis. This rule change was made AFTER seeing dev results
and is recorded as PREREG_DEVIATIONS item 17.

Statistic for every comparison: **95% paired event-level bootstrap** — per event, the metric averaged over the 3 seeds where
finite; difference on the events common to both arms; B = 2000 resamples of events with replacement; RNG numpy
default_rng(0); percentile interval (2.5, 97.5). Identical to lora_summary.paired_boot used for the dev kill test.
One-sided bootstrap p = (1 + #{draws <= 0}) / (B + 1) (for decreases, #{draws >= 0}).

- **PRIMARY test, per (model, detector)** for detectors oracle, robust_z, lstm_telemanom: PASS iff the lower bound of the 95%
  CI of [claim precision(table_cite+abstain, detector) − claim precision(free_text)] is > 0. For LoRA v2 models the baseline is
  the base model's prompted free_text (LoRA v2 has no free_text condition).
- **LoRA v2 (secondary)**: per detector, PASS iff LB of [claim precision(LoRA v2 table_cite+abstain) − claim precision(prompted
  base table_cite+abstain)] > 0.
- **Unsupported root-cause reduction**: scored ONLY for models whose free_text rc_unsup/ev on TEST (pooled mean over the 3
  seeds and all test events) is **strictly > 0**; then PASS iff the 95% CI upper bound of [rc_unsup(table_cite+abstain) −
  rc_unsup(free_text)] is < 0; otherwise reported as "not applicable".
- **Line-level verdict (PRIMARY)**: **PASS** iff, for EVERY primary model (Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, and both
  LoRA v2 models), the primary test passes under the oracle detector AND under at least one real detector (robust_z or
  lstm_telemanom). Otherwise FAIL; INCOMPLETE if a primary cell could not be computed (e.g. a generation step failed).
  Secondary models: the same rule is reported per model and per cell but does not enter the line verdict. All other numbers
  are reported per cell.
- **Multiple comparisons (secondary report)**: Holm step-down over the one-sided bootstrap p-values at family-wise alpha
  0.025 (one-sided, matching a 95% two-sided CI) for (a) all primary-rule cells (all models × 3 detectors), (b) the 6 LoRA-vs-
  prompted cells, (c) the applicable rc-reduction cells.
- **Original dev rule on test (transparency)**: per detector, PASS iff for every prompted model both the precision CI and
  the rc-reduction CI exclude 0 in the favourable direction (no applicability exemption); reported alongside.
- Implementation: src/test_verdict.py → runs/<ts>_test/TEST_VERDICT.md + test_verdict.json.

## 6. Pre-registered extras

On TEST (descriptive only, no influence on the verdict, no extra generation):
- detector interval precision / recall / F1 / event recall of the three frozen detectors on the test windows
  (src/detector_eval_split.py → detector_eval_test.*);
- 2×2 ablation contrasts (citation × abstention) from the test outputs (src/ablations.py → ABLATIONS_TEST.md);
- LLM-judge spot check on a random sample of <= 200 test claims: stratified by model × condition (table_cite,
  table_cite+abstain) × detector, perturb none, non-abstain claims, equal allocation, numpy default_rng(20261119)
  (src/judge.py sample); judge Qwen/Qwen3-32B (public, not a generator), T=0, fixed rubric (src/judge.py RUBRIC).

On DEV only: ablations (re-using the dev scale outputs), detector sensitivity (robust_z thr ∈ {3,4,5,6,7}; Telemanom NDT
smoothing span ∈ {5,10,30,105} and pruning p ∈ {0.05,0.13,0.30}; Qwen2.5-7B prompted and LoRA v2 7B, table_cite+abstain,
3 seeds; configs/dev_sensitivity.yaml), LLM judge on 200 dev claims (seed 20261118), and a dev re-run of all models with the
faithful lstm_telemanom (configs/dev_ndt.yaml) so dev and test lstm numbers are comparable.

## 7. Exact execution

`tmux new-session -d -s dv-telemetry-test "bash src/chain_test.sh"` on group-3 (CHAIN_STAMP = UTC launch time). Test part:
1. `python src/test_guard.py --check` (TEST_PREREG.sha256, TEST_PREREG_SRC.sha256, test index hashes);
2. `python src/build_windows.py --config configs/test_windows.yaml --out runs/<ts>_test/windows --locked-test` (claims
   runs/<ts>_test as the single test run; refuses if any other runs/*_test/TEST_STARTED exists);
3. `python src/detector_eval_split.py --windows runs/<ts>_test/windows --dets oracle robust_z lstm_telemanom ...`;
4. `python src/run_scale.py --config configs/test_prompted.yaml --reuse-run runs/<ts>_test/windows --out-dir runs/<ts>_test/prompted --name test_prompted --locked-test --models Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct`;
5. `python src/run_scale.py --config configs/test_lora.yaml --reuse-run runs/<ts>_test/windows --out-dir runs/<ts>_test/lora --name test_lora --locked-test --models Qwen2.5-3B-Instruct-lora-sft-v2 Qwen2.5-7B-Instruct-lora-sft-v2`;
6. same as 4 with `--models Qwen3-8B Qwen2.5-14B-Instruct Qwen3-14B Qwen2.5-32B-Instruct`;
7. `python src/aggregate_seeds.py --run runs/<ts>_test/{prompted,lora}`; `python src/test_verdict.py --prompted runs/<ts>_test/prompted --lora runs/<ts>_test/lora --events runs/<ts>_test/windows/events_used.json --out runs/<ts>_test --prefix TEST`; `python src/ablations.py --prompted runs/<ts>_test/prompted --out runs/<ts>_test --tag TEST`.
A failed generation step is recorded and stops all later test-generation steps (never re-run automatically; run_scale never
regenerates an existing raw file); scoring of whatever exists still runs. Every GPU job is appended to H200_HOURS.log.

## 8. Code identity

Frozen sha256 of every src/*.py and configs/test_*.yaml at freeze: TEST_PREREG_SRC.sha256 (reproduced below). The project
directory is not a git repository; these hashes identify the code.

```
b334047a55f3eaac8132a1bfbb5e768014f5a6a159b1d514ac2a0ce88710a473  src/ablations.py
613352f8d07d353139c5b6a6600a6513411659e2eb89c45bd45d9f78db857075  src/abstain_recount.py
0bf7f6ed15c1f2fe733883c85d8dd36598761d6b5de978c913a63ab274060a55  src/aggregate_seeds.py
c56699c334cc9f7757d89a118a3d11124243986674062cc30e14551b76743efa  src/build_windows.py
9cefff4f3fdf499318e4a6311ae4c8cd0d6857e935ba5741f4df49888ff47793  src/clustered_score.py
c3a4390695b088a827f52a2bc8a09ace3f3645566155698c1fd3a8416bf84411  src/data.py
63271fa9d38178f93fb3453fac43c6de5bbb70e1cc62dd03b0f57fb6590695d4  src/det_metrics.py
30545aab4ef18ab93fbfc0312e0508c7a4c3ae8ddae7819709afe5f06fdb2e30  src/detector.py
b75efc425a48467aba38da9d051c3b079a9b3458b288b40c0e2790644459da82  src/detector_eval_split.py
e98fef0e9c813e2825dd51e02c73059d409ff46da27e526572b337243155dc2c  src/download_judge.py
e0c6cd49f2ebf54c9e8d080e2afad01c3398e914d8b40bf1e14ee92405f4f5e4  src/download_models.py
015404bfdd0fe46c767bb7f4d9b357fbbffa37b8bdc3e5abafcd30769fa0d904  src/eval_detectors.py
0ed34e57ffc1ad53c2ed85e0060c585d752eb75d282c33be5ac335648e72e544  src/eval_health.py
cf184d5c0e283749cfee864d1db138929f33a9b2e8374987e0d7000d5b48cf7b  src/evidence.py
245e2f8d476b6de45ac923e2d07b74204262907bd89915b2905c3fdbf18e86a4  src/indep_score.py
eb01ea8175d70b54c318d185c20aed789d14e58696546c162099ab7bff38a3a6  src/judge.py
4173b380b0fd144e21d7ee81303dc0c678274897da2acef08209a4288b3344b1  src/kill_test.py
a3f4fe67d3b2053bfdc6448d9f6b136caec4d35abfa6f18c7371178df6f7fdda  src/learned_detector.py
30e1a64772eb7c8d65c93736c71e9e3a9b0fee7db6c7d50025d84a02ddfe8f9a  src/llm_claims.py
372d3137ccaf5230cbe30ac8d38001167106df4cfc891578987520627311ff8a  src/lora_summary.py
56e8a31c9e541b9c02a42f830034a2b1b44dfda057c310886264b1ed23e9d6b6  src/make_paper_pkg.py
6b61dd8333f68e03201f1b562764c9dc6167c8364710760f931292c476a8f642  src/metrics.py
45c7fb52d47530a537cd103b6fa5857450c9bd991e6344dcd22d648cc5f67dd0  src/ndt_tune.py
78e8d6a859da2f89947e784835c8001971ae48b1e287906de1bd1079e3f2d98b  src/prep_splits.py
dea2497871614e797f284b7fbfd50cbb0edfd3e5774c25b9ed7d077c24c1567e  src/rescore_compare.py
99467d81b0f3026084d2a8cb2854d0735541ca6776173f7f9cef00bc17bd7c97  src/rescore_rcfix.py
f0753adc9d805f319595ed709d3170feb5cb1cb086006d388a1ea9687ef0e5c4  src/run.py
54a458ae57b0ef148c4ad5bebe6b425005a8b1d0f1119fb0ee02a9e991a1ad8a  src/run_scale.py
31b082255c95d504c5e5071dab9d2cb44e96876943fa092e8228dd8089c39e80  src/sanity_gen.py
8cfd59145e0d7f74527ff88c0e30b78769eb201b71480fc4cfed9e1f244754b7  src/sft_data.py
c7c5bd5a983ee3c22daba67dd8394fc85660246b2b751cbdcc452df9444a1334  src/test_guard.py
08ac76a65159136b1acd1b30dd02f8f0eeb6d9af35718e0e4c696c8496227640  src/test_verdict.py
1f7384b01729eb65e722707ba18bfcb6da48f0675acea1e8845a5c644aba8875  src/train_lora.py
41a08c7a8c2d72fb447871609c8afbb8db792a742e19dc26a2ef787bb7cc7e2c  src/train_lstm.py
eeb0134b540cc218dc6458a59b165bc5fb2f1870b357051a771de1e33d250461  src/train_lstm_ext.py
8f4f156ffa1b1d0b5887dcae7e7cffa288cffe01e7802eb36870227dcd94fb1c  src/verifier.py
1b9cac3b95567c91fbc5c5e83fcb911b9d6a1a663023e72fde146b0ecbd109e6  src/write_status.py
6fdadfaa811dab7a17637c0f88016b6be336d2f8443fcb0c656d75092bb3e69a  src/write_status_test.py
43a6c0caa6322b35902d4f8cd4dc27e796c0215f0d35c40046feff1af01d943b  src/chain_test.sh
2e61213f47a743311d96f0a7473142864a9521c9245b07c6cb22f0a9ee8414c6  configs/test_prompted.yaml
6cafd31ee3818ee70b96c843dc3795e1683bb602cb976e3ceb3712d9fc658f7b  configs/test_lora.yaml
37d787752787bb17977540f8c3f3c68900ef2fda77fd565693d3b7cc64dabed0  configs/test_windows.yaml
c49a0d221cee4c6012b03fdb0bb8f053375e86797e9ce71e5f3f9ef0ab5d9aa9  configs/dev_sensitivity.yaml
f8a1d91627d89e65b930c306d1e8f9a536cc235ea6c007adc99e9a68b897fa84  configs/dev_ndt.yaml
```

Frozen 2026-11-18T20:45:09Z (UTC). sha256 of this file: TEST_PREREG.sha256.
