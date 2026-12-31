# RESULTS: Telemetry S1 kill test (deterministic Python baseline vs LLM)

Written 2026-12-15 (PT) by the authors. Post-hoc revision analysis; it does not change TEST_PREREG.md or the locked-test verdict.
CPU only (the GPU server). Every number below comes from a script in kill_test/ run on the files named in "Inputs".

## Status
- Deterministic baseline: built and scored with the frozen scorer and the strict scorer on dev and on the post-hoc test windows.
- Primary LLM comparison (regenerated anchors from the GPU ablation session): DONE on test (section 5), added
  2026-12-15 afternoon PT. The ablation session's anchor check passed (28 primary cells, 0 failures, all within the
  published CIs; logs/ANCHORS_MATCH 2026-12-15 12:53 PT).
- Secondary LLM comparison (dev only): surviving dev per-claim outputs, clearly labelled below (section 3).
- Regenerated DEV outputs: scored and compared, labelled dev (section 6).

## Inputs
- Frozen code: repo code/ at 5a4b456; 44/44 files match prereg/TEST_PREREG_SRC.sha256.reconstructed.
- Dev windows: the GPU server mirror runs/20261115_051645_run2_dev/windows.pkl (223 events; identical content to the GPU server
  20261123_devcheck_windows). Dev evidence tables: the GPU server ablations runs/abl_dev/evidence_tables.json
  (oracle, robust_z, lstm_telemanom = faithful NDT, lstm_static).
- Test windows: the GPU server ablations runs/20261215_posthoc_test_windows/w (POSTHOC_NOT_LOCKED_TEST, 300 events). Test evidence
  tables: runs/abl_test/evidence_tables.json (oracle, robust_z, lstm_telemanom faithful).
- Naming: in the pre-item-16 dev runs the label "lstm_telemanom" is the static-threshold detector, renamed lstm_static.
  The paper's dev table (results/main_dev.csv) reports both lstm_telemanom (faithful) and lstm_static.
- Reproduction gate: frozen_eval.py on the devcheck 7B LoRA raw outputs reproduced the stored per-event
  claim_precision, claims_per_event and abstain_sample_frac exactly (22,248 values, 0 mismatches at 1e-9).

## Strict scorer freeze
- Freeze commit: 18704cf48c20986a06388a7909b95c26cef07287, committed 2026-12-15 01:15:06 PT.
- sha256 STRICT_SCORER_SPEC.md: 12dcd1552a93e9f06b63b677ec4765cdf6f3f99d850118982b12442c617f5c9e
- sha256 strict_scorer.py (as frozen): 6241d334ca635a6e9cb3e2514cc7e23325e45b595d0e795d5a38d54741a6a89b
- First strict scoring started 2026-12-15 01:15:13 PT, after the freeze.
- Deviation 1 (channel-name normalisation bug in check (c)): see STRICT_SCORER_SPEC.md section 6.

## Baseline definition (kill_test/det_baseline.py)
One observation claim per evidence row, copying channel, t_start, t_end, direction and peak_z (magnitude_z), citing that row;
one temporal_relation claim (earliest-onset row's channel precedes the next distinct channel) when onsets differ; always a
root-cause abstain claim. Weak-evidence abstention: if every row has |peak_z| < 3.0 (fixed a priori), only abstain claims.
No gold labels, no ML. Items = events with a non-empty table for that detector (same items as table_cite prompts).

## 1. Baseline, frozen scorer and strict scorer
Event-macro means, 95% bootstrap CI over events (B = 2000, seed 0). coverage = share of events with >= 1 eligible claim;
yield = eligible clustered claims per event; abst = abstain_sample_frac.

| split | detector | n | frozen claim precision | coverage | yield | abst | strict precision | (a) mag | (b) cite | (c) text |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | oracle | 217 | 0.725 [0.688, 0.759] | 0.829 [0.779, 0.880] | 4.599 [4.212, 5.000] | 1.000 | 0.724 [0.688, 0.759] | 0.999 | 1.000 | 1.000 |
| dev | robust_z | 189 | 0.448 [0.405, 0.490] | 1.000 | 6.704 [6.206, 7.233] | 1.000 | 0.447 [0.405, 0.489] | 0.997 | 1.000 | 1.000 |
| dev | lstm_telemanom (faithful) | 222 | 0.083 [0.060, 0.106] | 1.000 | 4.608 [4.374, 4.838] | 1.000 | 0.082 [0.059, 0.106] | 0.996 | 1.000 | 1.000 |
| dev | lstm_static | 221 | 0.315 [0.283, 0.349] | 1.000 | 7.507 [6.919, 8.095] | 1.000 | 0.305 [0.273, 0.340] | 0.986 | 1.000 | 1.000 |
| test (post-hoc) | oracle | 292 | 0.719 [0.689, 0.750] | 0.880 [0.842, 0.918] | 4.699 [4.445, 4.952] | 1.000 | 0.714 [0.683, 0.746] | 0.995 | 1.000 | 1.000 |
| test (post-hoc) | robust_z | 265 | 0.450 [0.414, 0.486] | 1.000 | 6.985 [6.502, 7.479] | 1.000 | 0.449 [0.413, 0.484] | 0.995 | 1.000 | 1.000 |
| test (post-hoc) | lstm_telemanom (faithful) | 294 | 0.088 [0.067, 0.111] | 0.993 [0.983, 1.000] | 5.024 [4.813, 5.245] | 1.000 | 0.085 [0.064, 0.107] | 0.996 | 1.000 | 1.000 |

## 2. Published LLM numbers (as reported in results/main_test.csv and results/main_dev.csv, table_cite+abstain, 3 seeds)
These are per-event summary numbers from the paper package; the underlying test outputs were lost with the cloud GPU instance.

| split | model | oracle | robust_z | lstm_telemanom | lstm_static |
|---|---|---|---|---|---|
| test | Qwen2.5-3B-Instruct | 0.446 [0.424, 0.468] | 0.337 [0.312, 0.363] | 0.106 [0.091, 0.121] | - |
| test | Qwen2.5-7B-Instruct | 0.582 [0.559, 0.604] | 0.421 [0.394, 0.449] | 0.100 [0.085, 0.115] | - |
| test | Qwen2.5-3B LoRA v2 | 0.693 [0.665, 0.720] | 0.437 [0.403, 0.472] | 0.112 [0.095, 0.129] | - |
| test | Qwen2.5-7B LoRA v2 | 0.780 [0.753, 0.807] | 0.533 [0.494, 0.572] | 0.114 [0.089, 0.138] | - |
| test (post-hoc) | deterministic baseline | 0.719 [0.689, 0.750] | 0.450 [0.414, 0.486] | 0.088 [0.067, 0.111] | - |
| dev | Qwen2.5-3B-Instruct | 0.450 [0.423, 0.477] | 0.325 [0.296, 0.354] | 0.098 [0.081, 0.114] | 0.222 [0.200, 0.245] |
| dev | Qwen2.5-7B-Instruct | 0.577 [0.549, 0.604] | 0.407 [0.375, 0.439] | 0.104 [0.084, 0.126] | 0.268 [0.241, 0.295] |
| dev | Qwen2.5-3B LoRA v2 | 0.681 [0.646, 0.713] | 0.433 [0.392, 0.473] | 0.101 [0.078, 0.125] | 0.306 [0.277, 0.338] |
| dev | Qwen2.5-7B LoRA v2 | 0.765 [0.733, 0.798] | 0.536 [0.492, 0.580] | 0.092 [0.070, 0.116] | 0.376 [0.338, 0.414] |
| dev | deterministic baseline | 0.725 [0.688, 0.759] | 0.448 [0.405, 0.490] | 0.083 [0.060, 0.106] | 0.315 [0.283, 0.349] |

Reading (published numbers only, not a paired comparison): on test the baseline is above both prompted base models under
oracle and robust_z, and above or level with them under lstm_telemanom; the 7B LoRA v2 is above the baseline under all three
detectors (0.780 vs 0.719, 0.533 vs 0.450, 0.114 vs 0.088); the 3B LoRA v2 is below the baseline under oracle (0.693 vs
0.719) and robust_z (0.437 vs 0.450). The test baseline uses the post-hoc rebuilt windows, which should equal the lost
locked-test windows but cannot be checked against them.

## 3. Secondary LLM comparison on dev (surviving per-claim outputs)
- "retrain" = the GPU server 20261123_devcheck LoRA v2 retrained adapters, 8 samples, seeds 0-2 (not the paper's original adapters).
- "devsingle" = early single-generation dev runs (run2_dev, lstm_dev), rebuilt from claims.jsonl; its "lstm_telemanom" label
  is lstm_static.

| arm | detector | n | frozen precision | coverage | yield | strict precision | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | oracle | 217 | 0.725 [0.688, 0.759] | 0.829 | 4.599 | 0.724 [0.688, 0.759] | 0.999 | 1.000 | 1.000 |
| 7B LoRA v2 retrain tc+abs | oracle | 217 | 0.751 [0.717, 0.782] | 0.986 | 5.276 | 0.725 [0.692, 0.758] | 0.972 | 0.917 | 0.999 |
| 3B LoRA v2 retrain tc+abs | oracle | 217 | 0.689 [0.654, 0.722] | 1.000 | 5.992 | 0.666 [0.632, 0.700] | 0.976 | 0.907 | 0.997 |
| 7B devsingle tc+abs | oracle | 216 | 0.635 [0.594, 0.674] | 1.000 | 4.486 | 0.122 [0.090, 0.157] | 0.980 | 0.889 | 0.241 |
| 3B devsingle tc+abs | oracle | 217 | 0.647 [0.603, 0.690] | 1.000 | 2.608 | 0.492 [0.445, 0.540] | 0.982 | 0.860 | 0.823 |
| Qwen3-8B devsingle tc+abs | oracle | 217 | 0.662 [0.626, 0.697] | 1.000 | 4.488 | 0.175 [0.144, 0.209] | 0.988 | 0.905 | 0.284 |
| baseline | robust_z | 189 | 0.448 [0.405, 0.490] | 1.000 | 6.704 | 0.447 [0.405, 0.489] | 0.997 | 1.000 | 1.000 |
| 7B LoRA v2 retrain tc+abs | robust_z | 189 | 0.534 [0.487, 0.578] | 0.977 | 5.679 | 0.519 [0.472, 0.564] | 0.996 | 0.923 | 0.998 |
| 3B LoRA v2 retrain tc+abs | robust_z | 189 | 0.442 [0.400, 0.484] | 1.000 | 6.704 | 0.429 [0.388, 0.469] | 0.997 | 0.914 | 0.994 |
| 7B devsingle tc+abs | robust_z | 189 | 0.469 [0.424, 0.514] | 1.000 | 4.222 | 0.063 [0.036, 0.093] | 0.979 | 0.912 | 0.203 |
| 3B devsingle tc+abs | robust_z | 189 | 0.497 [0.443, 0.550] | 1.000 | 2.481 | 0.346 [0.294, 0.397] | 0.988 | 0.857 | 0.797 |
| Qwen3-8B devsingle tc+abs | robust_z | 189 | 0.456 [0.415, 0.497] | 1.000 | 4.148 | 0.163 [0.126, 0.201] | 0.996 | 0.908 | 0.427 |
| baseline | lstm_static | 221 | 0.315 [0.283, 0.349] | 1.000 | 7.507 | 0.305 [0.273, 0.340] | 0.986 | 1.000 | 1.000 |
| 7B LoRA v2 retrain tc+abs | lstm_static | 221 | 0.401 [0.362, 0.441] | 0.988 | 5.706 | 0.374 [0.334, 0.413] | 0.983 | 0.924 | 0.998 |
| 3B LoRA v2 retrain tc+abs | lstm_static | 221 | 0.334 [0.301, 0.368] | 1.000 | 6.979 | 0.309 [0.277, 0.343] | 0.987 | 0.907 | 0.992 |
| 7B devsingle tc+abs | lstm_static (label lstm_telemanom) | 221 | 0.320 [0.282, 0.358] | 1.000 | 4.036 | 0.024 [0.012, 0.037] | 0.780 | 0.283 | 0.285 |
| 3B devsingle tc+abs | lstm_static (label lstm_telemanom) | 221 | 0.335 [0.290, 0.379] | 1.000 | 2.348 | 0.120 [0.089, 0.149] | 0.825 | 0.329 | 0.837 |
| Qwen3-8B devsingle tc+abs | lstm_static (label lstm_telemanom) | 221 | 0.302 [0.267, 0.339] | 1.000 | 3.891 | 0.042 [0.027, 0.058] | 0.824 | 0.283 | 0.460 |
| baseline | lstm_telemanom (faithful) | 222 | 0.083 [0.060, 0.106] | 1.000 | 4.608 | 0.082 [0.059, 0.106] | 0.996 | 1.000 | 1.000 |

Caveat on check (c) for devsingle: many prompted outputs say only the onset ("... starting at T"), so the single timestamp
is compared with t_end and fails the preregistered rule. Part of the low (c) and strict precision for devsingle is this
text style, not necessarily a contradiction. The rule was not changed.

## 4. Matched yield (spec section 5), dev, secondary
Micro precision; target = baseline yield. NA = target above the arm's maximum yield.

| detector | arm | yield | full micro frozen | full micro strict | at baseline yield: micro frozen | micro strict |
|---|---|---|---|---|---|---|
| oracle | baseline | 4.599 | 0.709 | 0.707 | 0.709 | 0.707 |
| oracle | 7B LoRA v2 retrain tc+abs | 5.276 | 0.730 | 0.705 | 0.768 | 0.742 |
| oracle | 3B LoRA v2 retrain tc+abs | 5.992 | 0.663 | 0.640 | 0.703 | 0.677 |
| robust_z | baseline | 6.704 | 0.426 | 0.425 | 0.426 | 0.425 |
| robust_z | 7B LoRA v2 retrain tc+abs | 5.679 | 0.498 | 0.479 | NA | NA |
| robust_z | 3B LoRA v2 retrain tc+abs | 6.704 | 0.421 | 0.405 | 0.421 | 0.405 |
| lstm_static | baseline | 7.507 | 0.298 | 0.288 | 0.298 | 0.288 |
| lstm_static | 7B LoRA v2 retrain tc+abs | 5.706 | 0.374 | 0.348 | NA | NA |
| lstm_static | 3B LoRA v2 retrain tc+abs | 6.979 | 0.322 | 0.297 | NA | NA |

The devsingle arms all have yield below the baseline yield (single sample, agreement always 1), so their matched values are NA.

## 5. PRIMARY: regenerated test anchors vs deterministic baseline (post-hoc test windows)
Inputs: server_work/telemetry_s1_ablations_20261215/work/runs/abl_test,
raw_<model>_seed{0,1,2}_anchors.jsonl (4 models x 3 seeds, 8 samples, 2302 prompts) and prompts_index_anchors.json,
copied to the GPU server killtest_work/inputs/regen/abl_test and laid out as work/regen_test (symlinks, prompts_index.json).
Scored with kill_test/frozen_eval.py and the strict scorer as fixed in 6db6842 (deviation 1); no scorer change since.
Check: frozen_eval reproduces every regenerated anchor value in anchors_vs_published.md (e.g. table_cite+abstain 7B LoRA
oracle 0.754, robust_z 0.511, lstm_telemanom 0.123; base models identical to published).
The baseline always abstains on root cause, so it is compared with both LLM conditions.

### 5a. LLM arms on their own events (marginal, event-macro, 95% bootstrap CI over events)
| condition | detector | model | n | frozen claim precision | coverage | yield | strict precision | (a) mag | (b) cite | (c) text |
|---|---|---|---|---|---|---|---|---|---|---|
| table_cite+abstain | oracle | 3B | 292 | 0.446 [0.424, 0.467] | 1.000 | 8.557 | 0.329 [0.307, 0.349] | 0.956 | 0.599 | 0.752 |
| table_cite+abstain | oracle | 7B | 292 | 0.582 [0.559, 0.604] | 1.000 | 9.384 | 0.167 [0.144, 0.191] | 0.953 | 0.775 | 0.339 |
| table_cite+abstain | oracle | 3B LoRA v2 | 292 | 0.701 [0.673, 0.727] | 1.000 | 6.192 | 0.685 [0.657, 0.714] | 0.984 | 0.915 | 0.999 |
| table_cite+abstain | oracle | 7B LoRA v2 | 292 | 0.754 [0.726, 0.781] | 0.995 | 5.372 | 0.733 [0.704, 0.761] | 0.979 | 0.915 | 0.998 |
| table_cite+abstain | robust_z | 3B | 265 | 0.337 [0.312, 0.363] | 1.000 | 8.361 | 0.213 [0.193, 0.234] | 0.976 | 0.636 | 0.758 |
| table_cite+abstain | robust_z | 7B | 265 | 0.421 [0.395, 0.449] | 1.000 | 10.111 | 0.086 [0.067, 0.107] | 0.971 | 0.822 | 0.340 |
| table_cite+abstain | robust_z | 3B LoRA v2 | 265 | 0.440 [0.406, 0.474] | 1.000 | 6.985 | 0.429 [0.394, 0.462] | 0.995 | 0.929 | 0.995 |
| table_cite+abstain | robust_z | 7B LoRA v2 | 265 | 0.511 [0.473, 0.550] | 0.977 | 5.761 | 0.501 [0.463, 0.540] | 0.994 | 0.945 | 0.997 |
| table_cite+abstain | lstm_telemanom | 3B | 294 | 0.115 [0.100, 0.132] | 1.000 | 7.836 | 0.035 [0.026, 0.045] | 0.971 | 0.550 | 0.767 |
| table_cite+abstain | lstm_telemanom | 7B | 294 | 0.107 [0.090, 0.124] | 1.000 | 7.978 | 0.019 [0.013, 0.027] | 0.973 | 0.728 | 0.312 |
| table_cite+abstain | lstm_telemanom | 3B LoRA v2 | 294 | 0.115 [0.094, 0.137] | 1.000 | 6.095 | 0.074 [0.056, 0.094] | 0.997 | 0.789 | 0.999 |
| table_cite+abstain | lstm_telemanom | 7B LoRA v2 | 294 | 0.123 [0.099, 0.149] | 0.977 | 5.328 | 0.089 [0.066, 0.113] | 0.995 | 0.811 | 0.999 |
| table_cite | oracle | 3B | 292 | 0.384 [0.365, 0.401] | 1.000 | 9.974 | 0.251 [0.234, 0.269] | 0.978 | 0.495 | 0.697 |
| table_cite | oracle | 7B | 292 | 0.489 [0.472, 0.508] | 1.000 | 11.017 | 0.106 [0.089, 0.122] | 0.912 | 0.642 | 0.335 |
| table_cite | oracle | 3B LoRA v2 | 292 | 0.692 [0.665, 0.720] | 1.000 | 6.364 | 0.678 [0.650, 0.707] | 0.988 | 0.901 | 0.999 |
| table_cite | oracle | 7B LoRA v2 | 292 | 0.745 [0.717, 0.772] | 1.000 | 5.578 | 0.728 [0.699, 0.757] | 0.983 | 0.909 | 0.997 |
| table_cite | robust_z | 3B | 265 | 0.270 [0.250, 0.291] | 1.000 | 10.098 | 0.151 [0.137, 0.167] | 0.975 | 0.515 | 0.688 |
| table_cite | robust_z | 7B | 265 | 0.351 [0.328, 0.375] | 1.000 | 11.927 | 0.048 [0.038, 0.059] | 0.947 | 0.670 | 0.346 |
| table_cite | robust_z | 3B LoRA v2 | 265 | 0.430 [0.397, 0.463] | 1.000 | 7.389 | 0.419 [0.386, 0.453] | 0.995 | 0.919 | 0.994 |
| table_cite | robust_z | 7B LoRA v2 | 265 | 0.499 [0.462, 0.539] | 0.997 | 6.107 | 0.488 [0.451, 0.526] | 0.995 | 0.933 | 0.997 |
| table_cite | lstm_telemanom | 3B | 294 | 0.112 [0.097, 0.126] | 1.000 | 9.773 | 0.031 [0.023, 0.040] | 0.986 | 0.429 | 0.704 |
| table_cite | lstm_telemanom | 7B | 294 | 0.094 [0.080, 0.108] | 1.000 | 10.313 | 0.015 [0.010, 0.022] | 0.946 | 0.614 | 0.334 |
| table_cite | lstm_telemanom | 3B LoRA v2 | 294 | 0.113 [0.093, 0.135] | 1.000 | 6.209 | 0.071 [0.053, 0.090] | 0.996 | 0.774 | 0.999 |
| table_cite | lstm_telemanom | 7B LoRA v2 | 294 | 0.130 [0.108, 0.155] | 0.990 | 5.670 | 0.087 [0.067, 0.110] | 0.995 | 0.786 | 0.999 |

Baseline on test (section 1): oracle frozen 0.719 / strict 0.714; robust_z 0.450 / 0.449; lstm_telemanom 0.088 / 0.085.

### 5b. Paired event-bootstrap differences, LLM minus baseline (kill_test/paired_diff.py)
Per event, precision is averaged over seeds; events where both arms have a defined per-event precision are paired;
B = 2000, seed 0, percentile 95% CI (same resampling as indep_score.bootstrap_ci). "n common" is below the marginal n
under oracle because the baseline's weak-evidence rule leaves 35 oracle events with only abstain claims (baseline
coverage 0.880), so the paired baseline means differ slightly from the marginal ones.

**table_cite+abstain** (vs baseline table_cite+abstain)

| detector | model | n common | LLM frozen | baseline frozen | paired diff frozen [95% CI] | LLM strict | baseline strict | paired diff strict [95% CI] |
|---|---|---|---|---|---|---|---|---|
| oracle | 3B | 257 | 0.452 | 0.719 | -0.268 [-0.290, -0.247] | 0.331 | 0.714 | -0.383 [-0.407, -0.360] |
| oracle | 7B | 257 | 0.577 | 0.719 | -0.143 [-0.165, -0.121] | 0.138 | 0.714 | -0.576 [-0.609, -0.542] |
| oracle | 3B LoRA v2 | 257 | 0.687 | 0.719 | -0.032 [-0.046, -0.018] | 0.671 | 0.714 | -0.044 [-0.060, -0.029] |
| oracle | 7B LoRA v2 | 256 | 0.746 | 0.718 | +0.028 [+0.008, +0.048] | 0.724 | 0.713 | +0.011 [-0.009, +0.031] |
| robust_z | 3B | 265 | 0.337 | 0.450 | -0.113 [-0.137, -0.090] | 0.213 | 0.449 | -0.236 [-0.262, -0.211] |
| robust_z | 7B | 265 | 0.421 | 0.450 | -0.029 [-0.050, -0.008] | 0.086 | 0.449 | -0.363 [-0.394, -0.330] |
| robust_z | 3B LoRA v2 | 265 | 0.440 | 0.450 | -0.010 [-0.023, +0.003] | 0.429 | 0.449 | -0.020 [-0.033, -0.007] |
| robust_z | 7B LoRA v2 | 261 | 0.511 | 0.455 | +0.057 [+0.037, +0.077] | 0.501 | 0.453 | +0.048 [+0.029, +0.069] |
| lstm_telemanom | 3B | 292 | 0.116 | 0.088 | +0.028 [+0.010, +0.045] | 0.035 | 0.085 | -0.050 [-0.066, -0.035] |
| lstm_telemanom | 7B | 292 | 0.108 | 0.088 | +0.020 [+0.007, +0.033] | 0.019 | 0.085 | -0.065 [-0.085, -0.046] |
| lstm_telemanom | 3B LoRA v2 | 292 | 0.115 | 0.088 | +0.027 [+0.016, +0.038] | 0.074 | 0.085 | -0.010 [-0.017, -0.005] |
| lstm_telemanom | 7B LoRA v2 | 289 | 0.123 | 0.088 | +0.036 [+0.024, +0.047] | 0.089 | 0.084 | +0.004 [-0.005, +0.014] |

**table_cite** (vs baseline table_cite+abstain)

| detector | model | n common | LLM frozen | baseline frozen | paired diff frozen [95% CI] | LLM strict | baseline strict | paired diff strict [95% CI] |
|---|---|---|---|---|---|---|---|---|
| oracle | 3B | 257 | 0.391 | 0.719 | -0.328 [-0.354, -0.305] | 0.248 | 0.714 | -0.466 [-0.495, -0.439] |
| oracle | 7B | 257 | 0.481 | 0.719 | -0.239 [-0.264, -0.214] | 0.087 | 0.714 | -0.627 [-0.658, -0.596] |
| oracle | 3B LoRA v2 | 257 | 0.680 | 0.719 | -0.040 [-0.055, -0.026] | 0.665 | 0.714 | -0.050 [-0.066, -0.034] |
| oracle | 7B LoRA v2 | 257 | 0.736 | 0.719 | +0.017 [-0.002, +0.037] | 0.718 | 0.714 | +0.004 [-0.016, +0.024] |
| robust_z | 3B | 265 | 0.270 | 0.450 | -0.180 [-0.205, -0.155] | 0.151 | 0.449 | -0.297 [-0.327, -0.268] |
| robust_z | 7B | 265 | 0.351 | 0.450 | -0.099 [-0.123, -0.076] | 0.048 | 0.449 | -0.401 [-0.433, -0.368] |
| robust_z | 3B LoRA v2 | 265 | 0.430 | 0.450 | -0.020 [-0.035, -0.006] | 0.419 | 0.449 | -0.029 [-0.043, -0.015] |
| robust_z | 7B LoRA v2 | 265 | 0.499 | 0.450 | +0.049 [+0.032, +0.068] | 0.488 | 0.449 | +0.039 [+0.022, +0.057] |
| lstm_telemanom | 3B | 292 | 0.112 | 0.088 | +0.024 [+0.006, +0.041] | 0.031 | 0.085 | -0.053 [-0.070, -0.039] |
| lstm_telemanom | 7B | 292 | 0.095 | 0.088 | +0.007 [-0.008, +0.021] | 0.016 | 0.085 | -0.069 [-0.089, -0.050] |
| lstm_telemanom | 3B LoRA v2 | 292 | 0.114 | 0.088 | +0.026 [+0.016, +0.036] | 0.072 | 0.085 | -0.013 [-0.020, -0.006] |
| lstm_telemanom | 7B LoRA v2 | 290 | 0.131 | 0.089 | +0.042 [+0.031, +0.054] | 0.088 | 0.085 | +0.002 [-0.006, +0.011] |

### 5c. Matched yield (spec section 5), test
Micro precision; claims ranked by sample agreement; target = baseline yield. NA = target above the arm's maximum yield.
| detector | arm | yield | full micro frozen | full micro strict | at baseline yield: micro frozen | micro strict | macro frozen | macro strict |
|---|---|---|---|---|---|---|---|---|
| oracle | baseline | 4.699 | 0.711 | 0.707 | 0.711 | 0.707 | 0.719 | 0.714 |
| oracle | 3B tc+abstain | 8.557 | 0.442 | 0.320 | 0.537 | 0.402 | 0.547 | 0.413 |
| oracle | 7B tc+abstain | 9.384 | 0.564 | 0.140 | 0.677 | 0.115 | 0.697 | 0.129 |
| oracle | 3B LoRA v2 tc+abstain | 6.192 | 0.676 | 0.659 | 0.704 | 0.683 | 0.722 | 0.702 |
| oracle | 7B LoRA v2 tc+abstain | 5.372 | 0.730 | 0.711 | 0.763 | 0.743 | 0.781 | 0.761 |
| oracle | 3B tc | 9.974 | 0.389 | 0.250 | 0.444 | 0.293 | 0.440 | 0.294 |
| oracle | 7B tc | 11.017 | 0.481 | 0.092 | 0.614 | 0.074 | 0.627 | 0.090 |
| oracle | 3B LoRA v2 tc | 6.364 | 0.669 | 0.654 | 0.707 | 0.691 | 0.720 | 0.706 |
| oracle | 7B LoRA v2 tc | 5.578 | 0.720 | 0.702 | 0.764 | 0.743 | 0.782 | 0.763 |
| robust_z | baseline | 6.985 | 0.415 | 0.413 | 0.415 | 0.413 | 0.450 | 0.449 |
| robust_z | 3B tc+abstain | 8.361 | 0.334 | 0.203 | 0.348 | 0.219 | 0.353 | 0.230 |
| robust_z | 7B tc+abstain | 10.111 | 0.417 | 0.072 | 0.468 | 0.071 | 0.467 | 0.083 |
| robust_z | 3B LoRA v2 tc+abstain | 6.985 | 0.428 | 0.413 | 0.428 | 0.413 | 0.440 | 0.429 |
| robust_z | 7B LoRA v2 tc+abstain | 5.761 | 0.479 | 0.465 | NA | NA | NA | NA |
| robust_z | 3B tc | 10.098 | 0.271 | 0.149 | 0.283 | 0.167 | 0.283 | 0.167 |
| robust_z | 7B tc | 11.927 | 0.349 | 0.043 | 0.428 | 0.043 | 0.426 | 0.052 |
| robust_z | 3B LoRA v2 tc | 7.389 | 0.411 | 0.397 | 0.420 | 0.407 | 0.439 | 0.428 |
| robust_z | 7B LoRA v2 tc | 6.107 | 0.463 | 0.450 | NA | NA | NA | NA |
| lstm_telemanom | baseline | 5.024 | 0.087 | 0.086 | 0.087 | 0.086 | 0.088 | 0.085 |
| lstm_telemanom | 3B tc+abstain | 7.836 | 0.117 | 0.035 | 0.112 | 0.043 | 0.108 | 0.041 |
| lstm_telemanom | 7B tc+abstain | 7.978 | 0.103 | 0.015 | 0.095 | 0.015 | 0.098 | 0.018 |
| lstm_telemanom | 3B LoRA v2 tc+abstain | 6.095 | 0.114 | 0.069 | 0.103 | 0.074 | 0.102 | 0.076 |
| lstm_telemanom | 7B LoRA v2 tc+abstain | 5.328 | 0.114 | 0.076 | 0.113 | 0.078 | 0.123 | 0.092 |
| lstm_telemanom | 3B tc | 9.773 | 0.111 | 0.029 | 0.089 | 0.036 | 0.091 | 0.038 |
| lstm_telemanom | 7B tc | 10.313 | 0.092 | 0.011 | 0.088 | 0.012 | 0.087 | 0.015 |
| lstm_telemanom | 3B LoRA v2 tc | 6.209 | 0.114 | 0.067 | 0.103 | 0.073 | 0.104 | 0.076 |
| lstm_telemanom | 7B LoRA v2 tc | 5.670 | 0.122 | 0.075 | 0.118 | 0.079 | 0.128 | 0.092 |

### 5d. Primary verdict
table_cite+abstain, frozen scorer: the 7B LoRA v2 beats the script under all three detectors (oracle +0.028
[+0.008, +0.048], robust_z +0.057 [+0.037, +0.077], lstm_telemanom +0.036 [+0.024, +0.047]). Under lstm_telemanom all four
models beat the script. Under oracle and robust_z the 3B base, 7B base and 3B LoRA v2 are below the script; only the
3B LoRA v2 robust_z difference (-0.010 [-0.023, +0.003]) is not significant.
table_cite+abstain, strict scorer: only the 7B LoRA v2 under robust_z beats the script (+0.048 [+0.029, +0.069]); its
oracle (+0.011 [-0.009, +0.031]) and lstm_telemanom (+0.004 [-0.005, +0.014]) differences are not significant. Every other
model is below the script under every detector on strict.
table_cite (no abstain instruction): frozen, the 7B LoRA v2 beats the script under robust_z (+0.049) and lstm_telemanom
(+0.042), oracle not significant (+0.017 [-0.002, +0.037]); the other models beat it only under lstm_telemanom (3B, 3B LoRA),
with 7B base lstm_telemanom not significant. Strict: only 7B LoRA v2 robust_z (+0.039 [+0.022, +0.057]) beats the script.
Matched yield: at the baseline yield the 7B LoRA v2 is above the baseline under oracle (tc+abstain micro frozen 0.763 vs
0.711, strict 0.743 vs 0.707); under robust_z its yield (5.761) is below the baseline yield (6.985), so NA; under
lstm_telemanom it is above on frozen micro (0.113 vs 0.087) but below on strict micro (0.078 vs 0.086). The 3B LoRA v2 is
about level with or below the baseline at matched yield under oracle and robust_z. The 7B base is above the baseline at
matched yield on frozen micro under robust_z (0.468 vs 0.415) but far below on strict (0.071 vs 0.413).

### 5e. Caveats
- The regenerated 7B LoRA v2 test anchors are lower than published, though within the published CIs: table_cite+abstain
  oracle 0.754 vs 0.780, robust_z 0.511 vs 0.533 (table_cite 0.745 vs 0.771, 0.499 vs 0.516); lstm_telemanom is higher
  (0.123 vs 0.114). With the published values the 7B LoRA v2 lead over the script would be larger. The LoRA anchors are
  the retrained v2 adapters (model name suffix "-retrain"), as in the ablation session.
- The test windows are the post-hoc rebuild (POSTHOC_NOT_LOCKED_TEST); they should equal the lost locked-test windows but
  cannot be checked against them.
- Strict check (c) penalises the prompted base models heavily ((c) about 0.31-0.34 for 7B base, 0.70-0.77 for 3B base),
  partly because of text style (see section 3 caveat); check (b) citation validity is also low for the base models.
  The rule was not changed.
- Paired comparisons drop events where either arm has no eligible claim; the baseline abstains on weak-evidence oracle events.
- Multiple comparisons: 24 paired tests per scorer across conditions; no multiplicity correction.

## 6. Regenerated DEV outputs vs deterministic baseline (labelled DEV)
Inputs: the GPU server runs/abl_dev raw_<model>_seed{0,1,2}.jsonl (4 models x 3 seeds, 8 samples, 5540 prompts including the
ablation conditions; only table_cite and table_cite+abstain are used here), copied to the GPU server inputs/regen/abl_dev and
laid out as work/regen_dev. Scored with the same scripts as section 5. Check: frozen values match the ablation session's
dev aggregate (abl_dev/ablation_agg.md) and, for the LoRA arms, the section 3 secondary dev numbers (7B LoRA tc+abstain
oracle 0.751, robust_z 0.534, lstm_static 0.401).

### 6a. DEV LLM arms, table_cite+abstain, marginal
| condition | detector | model | n | frozen claim precision | coverage | yield | strict precision | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|---|---|---|
| table_cite+abstain | oracle | 3B | 217 | 0.450 [0.423, 0.477] | 1.000 | 8.472 | 0.323 [0.299, 0.349] | 0.951 | 0.585 | 0.759 |
| table_cite+abstain | oracle | 7B | 217 | 0.577 [0.549, 0.604] | 1.000 | 9.077 | 0.165 [0.138, 0.191] | 0.953 | 0.778 | 0.349 |
| table_cite+abstain | oracle | 3B LoRA v2 | 217 | 0.689 [0.654, 0.721] | 1.000 | 5.997 | 0.666 [0.631, 0.700] | 0.976 | 0.907 | 0.997 |
| table_cite+abstain | oracle | 7B LoRA v2 | 217 | 0.751 [0.717, 0.782] | 0.986 | 5.276 | 0.725 [0.692, 0.758] | 0.972 | 0.917 | 0.999 |
| table_cite+abstain | robust_z | 3B | 189 | 0.325 [0.296, 0.354] | 1.000 | 8.339 | 0.206 [0.182, 0.232] | 0.963 | 0.607 | 0.736 |
| table_cite+abstain | robust_z | 7B | 189 | 0.407 [0.375, 0.439] | 1.000 | 9.845 | 0.083 [0.061, 0.106] | 0.970 | 0.800 | 0.342 |
| table_cite+abstain | robust_z | 3B LoRA v2 | 189 | 0.442 [0.400, 0.484] | 1.000 | 6.704 | 0.429 [0.388, 0.469] | 0.997 | 0.914 | 0.994 |
| table_cite+abstain | robust_z | 7B LoRA v2 | 189 | 0.534 [0.487, 0.578] | 0.977 | 5.679 | 0.519 [0.472, 0.564] | 0.996 | 0.923 | 0.998 |
| table_cite+abstain | lstm_telemanom | 3B | 222 | 0.092 [0.077, 0.107] | 1.000 | 7.698 | 0.037 [0.027, 0.047] | 0.966 | 0.552 | 0.739 |
| table_cite+abstain | lstm_telemanom | 7B | 222 | 0.103 [0.083, 0.124] | 1.000 | 7.405 | 0.029 [0.017, 0.043] | 0.981 | 0.724 | 0.316 |
| table_cite+abstain | lstm_telemanom | 3B LoRA v2 | 222 | 0.108 [0.085, 0.133] | 1.000 | 5.479 | 0.074 [0.053, 0.097] | 0.996 | 0.816 | 0.999 |
| table_cite+abstain | lstm_telemanom | 7B LoRA v2 | 222 | 0.096 [0.073, 0.120] | 0.976 | 4.803 | 0.073 [0.051, 0.097] | 0.995 | 0.830 | 0.998 |
| table_cite+abstain | lstm_static | 3B | 221 | 0.216 [0.194, 0.239] | 1.000 | 8.329 | 0.137 [0.120, 0.155] | 0.955 | 0.607 | 0.735 |
| table_cite+abstain | lstm_static | 7B | 221 | 0.270 [0.243, 0.298] | 1.000 | 8.561 | 0.080 [0.062, 0.097] | 0.965 | 0.791 | 0.453 |
| table_cite+abstain | lstm_static | 3B LoRA v2 | 221 | 0.334 [0.301, 0.368] | 1.000 | 6.980 | 0.309 [0.277, 0.343] | 0.987 | 0.907 | 0.992 |
| table_cite+abstain | lstm_static | 7B LoRA v2 | 221 | 0.401 [0.362, 0.441] | 0.988 | 5.704 | 0.374 [0.334, 0.413] | 0.983 | 0.924 | 0.998 |

Baseline on dev (section 1): oracle 0.725 / 0.724; robust_z 0.448 / 0.447; lstm_telemanom (faithful) 0.083 / 0.082;
lstm_static 0.315 / 0.305 (frozen / strict).

### 6b. DEV paired differences, LLM minus baseline

**DEV table_cite+abstain** (vs baseline)

| detector | model | n common | LLM frozen | baseline frozen | paired diff frozen [95% CI] | LLM strict | baseline strict | paired diff strict [95% CI] |
|---|---|---|---|---|---|---|---|---|
| oracle | 3B | 180 | 0.457 | 0.725 | -0.268 [-0.298, -0.238] | 0.320 | 0.724 | -0.404 [-0.435, -0.373] |
| oracle | 7B | 180 | 0.565 | 0.725 | -0.160 [-0.185, -0.134] | 0.135 | 0.724 | -0.589 [-0.629, -0.549] |
| oracle | 3B LoRA v2 | 180 | 0.675 | 0.725 | -0.050 [-0.067, -0.034] | 0.653 | 0.724 | -0.071 [-0.090, -0.054] |
| oracle | 7B LoRA v2 | 180 | 0.744 | 0.725 | +0.019 [-0.008, +0.047] | 0.716 | 0.724 | -0.008 [-0.034, +0.019] |
| robust_z | 3B | 189 | 0.325 | 0.448 | -0.122 [-0.153, -0.093] | 0.206 | 0.447 | -0.241 [-0.272, -0.212] |
| robust_z | 7B | 189 | 0.407 | 0.448 | -0.040 [-0.067, -0.016] | 0.083 | 0.447 | -0.364 [-0.402, -0.327] |
| robust_z | 3B LoRA v2 | 189 | 0.442 | 0.448 | -0.006 [-0.022, +0.013] | 0.429 | 0.447 | -0.018 [-0.035, +0.001] |
| robust_z | 7B LoRA v2 | 186 | 0.534 | 0.455 | +0.079 [+0.053, +0.107] | 0.519 | 0.454 | +0.065 [+0.038, +0.092] |
| lstm_telemanom | 3B | 222 | 0.092 | 0.083 | +0.009 [-0.010, +0.026] | 0.037 | 0.082 | -0.046 [-0.062, -0.030] |
| lstm_telemanom | 7B | 222 | 0.103 | 0.083 | +0.020 [+0.006, +0.034] | 0.029 | 0.082 | -0.054 [-0.075, -0.034] |
| lstm_telemanom | 3B LoRA v2 | 222 | 0.108 | 0.083 | +0.025 [+0.013, +0.039] | 0.074 | 0.082 | -0.008 [-0.017, +0.000] |
| lstm_telemanom | 7B LoRA v2 | 217 | 0.096 | 0.080 | +0.016 [+0.002, +0.031] | 0.073 | 0.080 | -0.007 [-0.019, +0.004] |
| lstm_static | 3B | 221 | 0.216 | 0.315 | -0.100 [-0.123, -0.077] | 0.137 | 0.305 | -0.168 [-0.192, -0.145] |
| lstm_static | 7B | 221 | 0.270 | 0.315 | -0.046 [-0.063, -0.029] | 0.080 | 0.305 | -0.226 [-0.255, -0.197] |
| lstm_static | 3B LoRA v2 | 221 | 0.334 | 0.315 | +0.019 [+0.004, +0.033] | 0.309 | 0.305 | +0.004 [-0.010, +0.018] |
| lstm_static | 7B LoRA v2 | 220 | 0.401 | 0.312 | +0.089 [+0.067, +0.113] | 0.374 | 0.302 | +0.072 [+0.052, +0.095] |

**DEV table_cite** (vs baseline)

| detector | model | n common | LLM frozen | baseline frozen | paired diff frozen [95% CI] | LLM strict | baseline strict | paired diff strict [95% CI] |
|---|---|---|---|---|---|---|---|---|
| oracle | 3B | 180 | 0.381 | 0.725 | -0.345 [-0.373, -0.314] | 0.229 | 0.724 | -0.495 [-0.526, -0.463] |
| oracle | 7B | 180 | 0.485 | 0.725 | -0.240 [-0.269, -0.210] | 0.080 | 0.724 | -0.644 [-0.681, -0.609] |
| oracle | 3B LoRA v2 | 180 | 0.670 | 0.725 | -0.055 [-0.074, -0.035] | 0.651 | 0.724 | -0.073 [-0.093, -0.052] |
| oracle | 7B LoRA v2 | 180 | 0.721 | 0.725 | -0.004 [-0.028, +0.019] | 0.700 | 0.724 | -0.024 [-0.048, -0.001] |
| robust_z | 3B | 189 | 0.268 | 0.448 | -0.180 [-0.212, -0.150] | 0.143 | 0.447 | -0.304 [-0.338, -0.272] |
| robust_z | 7B | 189 | 0.339 | 0.448 | -0.109 [-0.139, -0.082] | 0.057 | 0.447 | -0.390 [-0.430, -0.351] |
| robust_z | 3B LoRA v2 | 189 | 0.426 | 0.448 | -0.022 [-0.039, -0.005] | 0.412 | 0.447 | -0.035 [-0.052, -0.018] |
| robust_z | 7B LoRA v2 | 188 | 0.497 | 0.450 | +0.047 [+0.024, +0.071] | 0.484 | 0.449 | +0.035 [+0.012, +0.058] |
| lstm_telemanom | 3B | 222 | 0.084 | 0.083 | +0.001 [-0.021, +0.020] | 0.023 | 0.082 | -0.059 [-0.078, -0.041] |
| lstm_telemanom | 7B | 222 | 0.081 | 0.083 | -0.002 [-0.017, +0.012] | 0.022 | 0.082 | -0.061 [-0.081, -0.041] |
| lstm_telemanom | 3B LoRA v2 | 222 | 0.103 | 0.083 | +0.021 [+0.009, +0.033] | 0.073 | 0.082 | -0.010 [-0.018, -0.001] |
| lstm_telemanom | 7B LoRA v2 | 218 | 0.101 | 0.084 | +0.017 [+0.003, +0.031] | 0.076 | 0.084 | -0.007 [-0.019, +0.004] |
| lstm_static | 3B | 221 | 0.174 | 0.315 | -0.142 [-0.167, -0.117] | 0.092 | 0.305 | -0.213 [-0.241, -0.188] |
| lstm_static | 7B | 221 | 0.221 | 0.315 | -0.094 [-0.114, -0.074] | 0.052 | 0.305 | -0.253 [-0.283, -0.225] |
| lstm_static | 3B LoRA v2 | 221 | 0.327 | 0.315 | +0.012 [-0.004, +0.027] | 0.305 | 0.305 | -0.000 [-0.016, +0.015] |
| lstm_static | 7B LoRA v2 | 220 | 0.396 | 0.317 | +0.079 [+0.058, +0.100] | 0.372 | 0.307 | +0.066 [+0.046, +0.087] |

### 6c. DEV matched yield
| detector | arm | yield | full micro frozen | full micro strict | at baseline yield: micro frozen | micro strict |
|---|---|---|---|---|---|---|
| oracle | baseline | 4.599 | 0.709 | 0.707 | 0.709 | 0.707 |
| oracle | 3B tc+abstain | 8.472 | 0.450 | 0.317 | 0.544 | 0.401 |
| oracle | 7B tc+abstain | 9.077 | 0.558 | 0.134 | 0.673 | 0.136 |
| oracle | 3B LoRA v2 tc+abstain | 5.997 | 0.663 | 0.639 | 0.702 | 0.677 |
| oracle | 7B LoRA v2 tc+abstain | 5.276 | 0.730 | 0.705 | 0.768 | 0.742 |
| oracle | 3B tc | 9.688 | 0.381 | 0.231 | 0.437 | 0.285 |
| oracle | 7B tc | 10.544 | 0.483 | 0.089 | 0.626 | 0.078 |
| oracle | 3B LoRA v2 tc | 6.273 | 0.666 | 0.645 | 0.709 | 0.686 |
| oracle | 7B LoRA v2 tc | 5.659 | 0.715 | 0.694 | 0.772 | 0.748 |
| robust_z | baseline | 6.704 | 0.426 | 0.425 | 0.426 | 0.425 |
| robust_z | 3B tc+abstain | 8.339 | 0.321 | 0.201 | 0.346 | 0.223 |
| robust_z | 7B tc+abstain | 9.845 | 0.392 | 0.063 | 0.451 | 0.070 |
| robust_z | 3B LoRA v2 tc+abstain | 6.704 | 0.421 | 0.405 | 0.421 | 0.405 |
| robust_z | 7B LoRA v2 tc+abstain | 5.679 | 0.498 | 0.479 | NA | NA |
| robust_z | 3B tc | 10.000 | 0.265 | 0.137 | 0.286 | 0.161 |
| robust_z | 7B tc | 11.554 | 0.334 | 0.047 | 0.409 | 0.052 |
| robust_z | 3B LoRA v2 tc | 6.965 | 0.411 | 0.395 | 0.417 | 0.401 |
| robust_z | 7B LoRA v2 tc | 6.146 | 0.462 | 0.448 | NA | NA |
| lstm_telemanom | baseline | 4.608 | 0.074 | 0.073 | 0.074 | 0.073 |
| lstm_telemanom | 3B tc+abstain | 7.698 | 0.088 | 0.030 | 0.093 | 0.046 |
| lstm_telemanom | 7B tc+abstain | 7.405 | 0.090 | 0.017 | 0.086 | 0.022 |
| lstm_telemanom | 3B LoRA v2 tc+abstain | 5.479 | 0.101 | 0.062 | 0.092 | 0.065 |
| lstm_telemanom | 7B LoRA v2 tc+abstain | 4.803 | 0.090 | 0.062 | 0.089 | 0.063 |
| lstm_telemanom | 3B tc | 9.640 | 0.083 | 0.020 | 0.082 | 0.034 |
| lstm_telemanom | 7B tc | 9.739 | 0.074 | 0.013 | 0.075 | 0.019 |
| lstm_telemanom | 3B LoRA v2 tc | 5.704 | 0.097 | 0.060 | 0.091 | 0.063 |
| lstm_telemanom | 7B LoRA v2 tc | 5.113 | 0.086 | 0.059 | 0.087 | 0.063 |
| lstm_static | baseline | 7.507 | 0.298 | 0.288 | 0.298 | 0.288 |
| lstm_static | 3B tc+abstain | 8.329 | 0.214 | 0.131 | 0.220 | 0.138 |
| lstm_static | 7B tc+abstain | 8.561 | 0.254 | 0.069 | 0.263 | 0.070 |
| lstm_static | 3B LoRA v2 tc+abstain | 6.980 | 0.322 | 0.297 | NA | NA |
| lstm_static | 7B LoRA v2 tc+abstain | 5.704 | 0.374 | 0.347 | NA | NA |
| lstm_static | 3B tc | 10.030 | 0.175 | 0.089 | 0.183 | 0.099 |
| lstm_static | 7B tc | 10.456 | 0.214 | 0.044 | 0.237 | 0.049 |
| lstm_static | 3B LoRA v2 tc | 7.201 | 0.317 | 0.294 | NA | NA |
| lstm_static | 7B LoRA v2 tc | 6.145 | 0.366 | 0.340 | NA | NA |

DEV reading: table_cite+abstain, frozen: 7B LoRA v2 beats the script under robust_z (+0.079), lstm_static (+0.089) and
lstm_telemanom (+0.016 [+0.002, +0.031]); under oracle +0.019 [-0.008, +0.047] is not significant on the paired common
events (marginal 0.751 vs 0.725). 3B LoRA v2 beats it only under lstm_static (+0.019) and lstm_telemanom (+0.025). Strict:
7B LoRA v2 beats the script under robust_z (+0.065) and lstm_static (+0.072); no other arm beats it under any detector.

## Verdict (updated with the primary test comparison)
On the frozen scorer the deterministic script is competitive: it beats the published prompted 3B/7B base models on test
under oracle and robust_z, and is close under lstm_telemanom. The published 7B LoRA v2 stays above the script on test under
all three detectors; the 3B LoRA v2 does not beat it under oracle or robust_z. On dev, the retrained 7B LoRA v2 beats the
script on the frozen scorer and, at matched yield under oracle, on both scorers; the retrained 3B LoRA v2 is about level
with or below the script. Under the strict scorer the script keeps almost all of its frozen precision, while the prompted
single-generation dev outputs lose most of theirs, largely on text-vs-JSON consistency and citations. Primary (section 5): on the regenerated test anchors only the 7B LoRA v2 beats the script, under all three
detectors on the frozen scorer but only under robust_z on the strict scorer; under lstm_telemanom all LLMs beat the
script on the frozen scorer, but none clearly does on the strict scorer.
