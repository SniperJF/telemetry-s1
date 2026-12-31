# Kill test: table_cite+abstain vs unconstrained free_text explainer (20261115_055836_scale)

Generated 2026-11-16 02:43 PST by src/kill_test.py from files only (seed_agg.json, indep_sum_*_seed*.json per_event blocks, H200_HOURS.log). DEV split only (223 events); the locked test split was never loaded. No new generations. **Re-issued after the clustered-scorer fix (PREREG_DEVIATIONS item 15)**: every raw output was rescored on CPU with src/clustered_score.py (src/rescore_rcfix.py); the pre-fix version of this file is KILL_TEST.pre_rcfix.md and the pre-fix summaries are in backup_pre_rcfix/.

## Question

Does the evidence-table + citation + abstention-instruction condition (table_cite+abstain) beat the unconstrained free-text explainer (free_text: no evidence table, no citation requirement, no abstention instruction) on (a) cause accuracy and (b) false/unsupported claims?

## What the scorer can and cannot measure

- **There is no direct root-cause / cause-accuracy metric.** The public labels the independent scorer uses (ESA-ADB per-channel anomaly intervals + category, and the synthetic generators' injected channel/time/type) carry **no physical cause**, so a stated cause (e.g. heater failure) can never be scored as correct. (a) can therefore only be answered through proxies:
  - `unsupported_root_cause_per_event` (rc_unsup/ev, PRIMARY, item 15 definition): per event, the number of root_cause_hypothesis claims NOT marked hedged (hypothesis-with-abstention) in each of the 8 samples, averaged over the 8 samples (an unparseable sample counts 0), then averaged over events -- every such claim is unsupported by construction (closest metric to 'false cause claims'). Secondary: share of events where >= 1 sample has an unhedged root-cause claim (rc_unh_any_ev) and share of samples with any root-cause claim, hedged or not (rc_any_smp). **Before the item-15 fix this column was ~1/223 for every group by construction** (claims of all events were clustered together and one representative kept per group).
  - `claim_precision`: fraction of eligible claims (observation / temporal_relation / root-cause) that the independent scorer marks fully correct against gold labels + raw signal (the false-claim metric for (b)); claims are clustered per event x key over the 8 samples (one representative each); unhedged root-cause clusters are eligible and incorrect, hedged ones and abstain claims are not eligible;
  - `channel_acc`, interval `IoU`, `direction_acc`: what/where/when localisation accuracy of observation claims (reported below as the closest thing to 'cause accuracy' -- they score *which channel, when, which direction*, not *why*).
- Abstention rate (abstain_ev) = fraction of events where at least one of the 8 samples contains an `abstain` claim; 'abst smp' = per-sample abstain share = per event, share of the 8 samples containing an abstain claim, averaged over events. Source: indep_sum (clustered_score rcfix scorer, PREREG_DEVIATIONS item 15; same parser/definition as abstain_recount.json) (identical per event to abstain_recount.json, checked by rescore_rcfix.py).
- AURC: area under the agreement-ranked (8-sample self-consistency) risk-coverage curve, lower is better; only a t-CI over seeds exists (AURC has no per-event decomposition, so no pooled event-bootstrap CI).

## Decision rule (stated before reading the numbers)

For each detector: **PASS** iff, for **every** model, the 95% CI of the difference (table_cite+abstain minus free_text, perturb=none) excludes 0 in the favourable direction for **both** claim precision (difference > 0) and unsupported root-cause claims/event (difference < 0). The CI used for the verdict is the **paired event bootstrap** (per event, average each condition over the 3 seeds, difference on common events, 2000 resamples, seed 0), because event sampling is the dominant source of variance; the t-CI over the 3 per-seed differences is reported alongside and the verdict under it is also given (with 3 seeds and near-identical seed means it can be degenerate, e.g. zero width). Where a detector has no free_text group of its own, the detector-independent free_text output (stored under the oracle label) is the baseline (see next section).

## Coverage of conditions

- free_text and free_text+abstain exist only under detector label(s): **oracle**. The free-text prompt contains a rendered raw telemetry window (40 points/channel) and **no detector output**, so run_scale.py generates it once per event and stores it under the first detector label (oracle); it is detector-independent. table_cite and table_cite+abstain exist for: lstm_telemanom, oracle, robust_z.
- Therefore, for robust_z and lstm_telemanom the verdict compares their table_cite+abstain against that same detector-independent free_text output (marked 'baseline = free_text|oracle label'). Paired differences use the events common to both groups (table_cite prompts are only built for events where the detector produced >= 1 row).

## Per model x detector x condition (perturb=none): mean over 3 seeds [95% t-CI] / pooled [95% event-bootstrap CI]

### detector = oracle

| model | condition | seeds | claim_prec t-CI | claim_prec pooled | rc_unsup/ev t-CI | rc_unsup/ev pooled | abstain t-CI | abstain pooled | abst smp t-CI | AURC t-CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | free_text | 3 | 0.026 [0.024, 0.028] | 0.026 [0.021, 0.031] | 0.354 [0.350, 0.359] | 0.354 [0.332, 0.376] | 0.999 [0.992, 1.005] | 0.999 [0.996, 1.000] | 0.693 [0.681, 0.705] | 0.981 [0.980, 0.982] |
| Qwen2.5-3B-Instruct | free_text+abstain | 3 | 0.017 [0.016, 0.018] | 0.017 [0.013, 0.021] | 0.001 [0.000, 0.002] | 0.001 [0.000, 0.002] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.945 [0.941, 0.950] | 0.991 [0.988, 0.994] |
| Qwen2.5-3B-Instruct | table_cite | 3 | 0.377 [0.372, 0.382] | 0.377 [0.352, 0.401] | 0.402 [0.393, 0.411] | 0.402 [0.378, 0.426] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.808 [0.800, 0.816] | 0.503 [0.496, 0.509] |
| Qwen2.5-3B-Instruct | table_cite+abstain | 3 | 0.450 [0.438, 0.462] | 0.450 [0.423, 0.477] | 0.004 [0.001, 0.008] | 0.004 [0.002, 0.007] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.946 [0.941, 0.952] | 0.396 [0.393, 0.400] |
| Qwen2.5-7B-Instruct | free_text | 3 | 0.025 [0.023, 0.026] | 0.025 [0.019, 0.030] | 0.329 [0.323, 0.336] | 0.329 [0.307, 0.352] | 0.320 [0.257, 0.383] | 0.320 [0.265, 0.377] | 0.054 [0.047, 0.061] | 0.974 [0.973, 0.976] |
| Qwen2.5-7B-Instruct | free_text+abstain | 3 | 0.020 [0.018, 0.022] | 0.020 [0.016, 0.026] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.872 [0.868, 0.875] | 0.975 [0.971, 0.980] |
| Qwen2.5-7B-Instruct | table_cite | 3 | 0.493 [0.486, 0.501] | 0.493 [0.470, 0.516] | 0.192 [0.181, 0.203] | 0.192 [0.173, 0.212] | 0.599 [0.549, 0.649] | 0.599 [0.538, 0.659] | 0.140 [0.131, 0.150] | 0.377 [0.361, 0.393] |
| Qwen2.5-7B-Instruct | table_cite+abstain | 3 | 0.577 [0.567, 0.586] | 0.577 [0.549, 0.604] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.995 [0.995, 0.995] | 0.995 [0.986, 1.000] | 0.704 [0.690, 0.717] | 0.334 [0.331, 0.336] |
| Qwen3-8B | free_text | 3 | 0.017 [0.015, 0.019] | 0.017 [0.012, 0.023] | 0.914 [0.913, 0.915] | 0.914 [0.896, 0.931] | 0.750 [0.722, 0.778] | 0.750 [0.698, 0.804] | 0.278 [0.274, 0.283] | 0.986 [0.986, 0.986] |
| Qwen3-8B | free_text+abstain | 3 | 0.020 [0.017, 0.022] | 0.020 [0.014, 0.026] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.999 [0.992, 1.005] | 0.999 [0.996, 1.000] | 0.891 [0.886, 0.896] | 0.986 [0.983, 0.988] |
| Qwen3-8B | table_cite | 3 | 0.537 [0.535, 0.539] | 0.537 [0.507, 0.565] | 0.434 [0.420, 0.448] | 0.434 [0.403, 0.467] | 0.504 [0.497, 0.510] | 0.504 [0.439, 0.568] | 0.232 [0.226, 0.238] | 0.351 [0.346, 0.356] |
| Qwen3-8B | table_cite+abstain | 3 | 0.625 [0.620, 0.630] | 0.625 [0.593, 0.657] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.998 [0.992, 1.005] | 0.998 [0.995, 1.000] | 0.837 [0.832, 0.842] | 0.307 [0.302, 0.312] |
| Qwen2.5-14B-Instruct | free_text | 3 | 0.045 [0.043, 0.047] | 0.045 [0.037, 0.054] | 0.001 [0.001, 0.002] | 0.001 [0.000, 0.003] | 0.972 [0.965, 0.978] | 0.972 [0.949, 0.991] | 0.541 [0.535, 0.548] | 0.944 [0.940, 0.949] |
| Qwen2.5-14B-Instruct | free_text+abstain | 3 | 0.041 [0.037, 0.044] | 0.041 [0.033, 0.050] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.999 [0.992, 1.005] | 0.999 [0.996, 1.000] | 0.897 [0.891, 0.904] | 0.951 [0.949, 0.953] |
| Qwen2.5-14B-Instruct | table_cite | 3 | 0.593 [0.586, 0.599] | 0.593 [0.560, 0.624] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.782 [0.775, 0.788] | 0.782 [0.728, 0.833] | 0.254 [0.243, 0.265] | 0.322 [0.317, 0.327] |
| Qwen2.5-14B-Instruct | table_cite+abstain | 3 | 0.589 [0.588, 0.590] | 0.589 [0.557, 0.619] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.995 [0.995, 0.995] | 0.995 [0.988, 1.000] | 0.723 [0.714, 0.733] | 0.310 [0.307, 0.312] |
| Qwen3-14B | free_text | 3 | 0.035 [0.032, 0.037] | 0.035 [0.026, 0.045] | 0.017 [0.015, 0.018] | 0.017 [0.010, 0.024] | 0.795 [0.789, 0.802] | 0.795 [0.744, 0.845] | 0.400 [0.393, 0.407] | 0.968 [0.965, 0.970] |
| Qwen3-14B | free_text+abstain | 3 | 0.029 [0.027, 0.031] | 0.029 [0.021, 0.040] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.956 [0.952, 0.960] | 0.974 [0.972, 0.976] |
| Qwen3-14B | table_cite | 3 | 0.642 [0.640, 0.644] | 0.642 [0.611, 0.673] | 0.000 [-0.000, 0.001] | 0.000 [0.000, 0.001] | 0.551 [0.523, 0.580] | 0.551 [0.485, 0.616] | 0.284 [0.273, 0.295] | 0.308 [0.306, 0.309] |
| Qwen3-14B | table_cite+abstain | 3 | 0.648 [0.642, 0.655] | 0.648 [0.619, 0.677] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.988 [0.986, 0.990] | 0.306 [0.303, 0.310] |
| Qwen2.5-32B-Instruct | free_text | 3 | 0.043 [0.039, 0.048] | 0.043 [0.035, 0.053] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.001] | 0.842 [0.808, 0.876] | 0.842 [0.797, 0.885] | 0.360 [0.342, 0.379] | 0.956 [0.953, 0.959] |
| Qwen2.5-32B-Instruct | free_text+abstain | 3 | 0.042 [0.040, 0.043] | 0.042 [0.033, 0.051] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.911 [0.906, 0.916] | 0.961 [0.958, 0.964] |
| Qwen2.5-32B-Instruct | table_cite | 3 | 0.613 [0.607, 0.619] | 0.613 [0.581, 0.645] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.714 [0.654, 0.775] | 0.714 [0.667, 0.765] | 0.237 [0.223, 0.250] | 0.307 [0.302, 0.313] |
| Qwen2.5-32B-Instruct | table_cite+abstain | 3 | 0.621 [0.609, 0.632] | 0.621 [0.590, 0.651] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.925 [0.920, 0.931] | 0.301 [0.297, 0.304] |

### detector = robust_z

| model | condition | seeds | claim_prec t-CI | claim_prec pooled | rc_unsup/ev t-CI | rc_unsup/ev pooled | abstain t-CI | abstain pooled | abst smp t-CI | AURC t-CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-3B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-3B-Instruct | table_cite | 3 | 0.268 [0.262, 0.275] | 0.268 [0.245, 0.292] | 0.409 [0.388, 0.430] | 0.409 [0.382, 0.437] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.810 [0.807, 0.812] | 0.649 [0.649, 0.649] |
| Qwen2.5-3B-Instruct | table_cite+abstain | 3 | 0.325 [0.321, 0.329] | 0.325 [0.296, 0.354] | 0.006 [0.003, 0.009] | 0.006 [0.003, 0.009] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.960 [0.957, 0.962] | 0.557 [0.547, 0.566] |
| Qwen2.5-7B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-7B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-7B-Instruct | table_cite | 3 | 0.339 [0.332, 0.345] | 0.339 [0.309, 0.367] | 0.194 [0.184, 0.203] | 0.194 [0.173, 0.215] | 0.637 [0.629, 0.644] | 0.637 [0.575, 0.702] | 0.152 [0.148, 0.155] | 0.550 [0.543, 0.558] |
| Qwen2.5-7B-Instruct | table_cite+abstain | 3 | 0.407 [0.404, 0.410] | 0.407 [0.375, 0.439] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.816 [0.810, 0.822] | 0.514 [0.509, 0.519] |
| Qwen3-8B | free_text | 0 | not run for this detector | | | | | | | |
| Qwen3-8B | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen3-8B | table_cite | 3 | 0.355 [0.353, 0.358] | 0.355 [0.326, 0.383] | 0.604 [0.599, 0.609] | 0.604 [0.567, 0.639] | 0.735 [0.722, 0.749] | 0.735 [0.677, 0.792] | 0.269 [0.257, 0.280] | 0.555 [0.547, 0.563] |
| Qwen3-8B | table_cite+abstain | 3 | 0.395 [0.388, 0.402] | 0.395 [0.360, 0.428] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.936 [0.930, 0.942] | 0.523 [0.520, 0.525] |
| Qwen2.5-14B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-14B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-14B-Instruct | table_cite | 3 | 0.344 [0.332, 0.356] | 0.344 [0.312, 0.377] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.873 [0.847, 0.899] | 0.873 [0.829, 0.914] | 0.336 [0.324, 0.349] | 0.577 [0.570, 0.584] |
| Qwen2.5-14B-Instruct | table_cite+abstain | 3 | 0.341 [0.339, 0.342] | 0.341 [0.309, 0.372] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.861 [0.852, 0.870] | 0.557 [0.551, 0.563] |
| Qwen3-14B | free_text | 0 | not run for this detector | | | | | | | |
| Qwen3-14B | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen3-14B | table_cite | 3 | 0.374 [0.368, 0.381] | 0.374 [0.339, 0.410] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.663 [0.623, 0.703] | 0.663 [0.598, 0.730] | 0.333 [0.324, 0.342] | 0.546 [0.544, 0.549] |
| Qwen3-14B | table_cite+abstain | 3 | 0.364 [0.360, 0.368] | 0.364 [0.330, 0.397] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.984 [0.981, 0.988] | 0.559 [0.557, 0.561] |
| Qwen2.5-32B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-32B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-32B-Instruct | table_cite | 3 | 0.354 [0.348, 0.359] | 0.354 [0.316, 0.389] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.841 [0.828, 0.854] | 0.841 [0.794, 0.887] | 0.316 [0.311, 0.321] | 0.565 [0.552, 0.578] |
| Qwen2.5-32B-Instruct | table_cite+abstain | 3 | 0.339 [0.336, 0.343] | 0.339 [0.306, 0.372] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.948 [0.943, 0.952] | 0.571 [0.566, 0.575] |

### detector = lstm_telemanom

| model | condition | seeds | claim_prec t-CI | claim_prec pooled | rc_unsup/ev t-CI | rc_unsup/ev pooled | abstain t-CI | abstain pooled | abst smp t-CI | AURC t-CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-3B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-3B-Instruct | table_cite | 3 | 0.182 [0.178, 0.186] | 0.182 [0.163, 0.200] | 0.391 [0.379, 0.404] | 0.391 [0.370, 0.413] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.802 [0.793, 0.810] | 0.764 [0.760, 0.767] |
| Qwen2.5-3B-Instruct | table_cite+abstain | 3 | 0.222 [0.219, 0.225] | 0.222 [0.200, 0.245] | 0.005 [0.005, 0.006] | 0.005 [0.002, 0.009] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.969 [0.966, 0.971] | 0.703 [0.695, 0.711] |
| Qwen2.5-7B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-7B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-7B-Instruct | table_cite | 3 | 0.220 [0.216, 0.223] | 0.220 [0.198, 0.244] | 0.195 [0.187, 0.203] | 0.195 [0.175, 0.216] | 0.653 [0.625, 0.681] | 0.653 [0.593, 0.710] | 0.137 [0.122, 0.153] | 0.733 [0.731, 0.734] |
| Qwen2.5-7B-Instruct | table_cite+abstain | 3 | 0.268 [0.264, 0.273] | 0.268 [0.241, 0.295] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.808 [0.797, 0.819] | 0.697 [0.692, 0.701] |
| Qwen3-8B | free_text | 0 | not run for this detector | | | | | | | |
| Qwen3-8B | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen3-8B | table_cite | 3 | 0.235 [0.235, 0.235] | 0.235 [0.211, 0.258] | 0.584 [0.570, 0.598] | 0.584 [0.554, 0.614] | 0.774 [0.729, 0.819] | 0.774 [0.719, 0.825] | 0.301 [0.293, 0.309] | 0.725 [0.721, 0.728] |
| Qwen3-8B | table_cite+abstain | 3 | 0.270 [0.260, 0.279] | 0.270 [0.240, 0.298] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.986 [0.986, 0.986] | 0.986 [0.968, 1.000] | 0.959 [0.956, 0.961] | 0.700 [0.696, 0.705] |
| Qwen2.5-14B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-14B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-14B-Instruct | table_cite | 3 | 0.244 [0.239, 0.249] | 0.244 [0.215, 0.275] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.929 [0.916, 0.942] | 0.929 [0.894, 0.961] | 0.440 [0.434, 0.446] | 0.698 [0.694, 0.702] |
| Qwen2.5-14B-Instruct | table_cite+abstain | 3 | 0.244 [0.240, 0.248] | 0.244 [0.218, 0.271] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.998 [0.992, 1.005] | 0.998 [0.995, 1.000] | 0.911 [0.905, 0.917] | 0.695 [0.695, 0.695] |
| Qwen3-14B | free_text | 0 | not run for this detector | | | | | | | |
| Qwen3-14B | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen3-14B | table_cite | 3 | 0.272 [0.266, 0.278] | 0.272 [0.244, 0.302] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.002] | 0.757 [0.725, 0.790] | 0.757 [0.703, 0.810] | 0.406 [0.401, 0.410] | 0.719 [0.716, 0.722] |
| Qwen3-14B | table_cite+abstain | 3 | 0.265 [0.263, 0.268] | 0.265 [0.237, 0.294] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.975 [0.970, 0.979] | 0.709 [0.701, 0.717] |
| Qwen2.5-32B-Instruct | free_text | 0 | not run for this detector | | | | | | | |
| Qwen2.5-32B-Instruct | free_text+abstain | 0 | not run for this detector | | | | | | | |
| Qwen2.5-32B-Instruct | table_cite | 3 | 0.240 [0.237, 0.244] | 0.240 [0.214, 0.268] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.887 [0.867, 0.906] | 0.887 [0.848, 0.923] | 0.393 [0.377, 0.409] | 0.728 [0.727, 0.729] |
| Qwen2.5-32B-Instruct | table_cite+abstain | 3 | 0.240 [0.233, 0.247] | 0.240 [0.213, 0.268] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.979 [0.972, 0.986] | 0.728 [0.722, 0.734] |

## Verdict: difference table_cite+abstain minus free_text (perturb=none)

Favourable direction: claim precision diff > 0; rc_unsup/ev diff < 0. 'ok' = paired event-bootstrap CI excludes 0 in the favourable direction.

### oracle

| model | metric | table_cite+abstain | free_text | diff t-CI (3 seeds) | diff paired event-boot | ok (boot) | ok (t) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | claim precision | 0.450 [0.438, 0.462] | 0.026 [0.024, 0.028] | 0.424 [0.410, 0.437] | 0.423 [0.397, 0.449] | yes | yes |
| Qwen2.5-3B-Instruct | unsupported root-cause claims/event | 0.004 [0.001, 0.008] | 0.354 [0.350, 0.359] | -0.350 [-0.355, -0.346] | -0.352 [-0.376, -0.327] | yes | yes |
| Qwen2.5-3B-Instruct | channel acc (info) | 0.953 [0.952, 0.954] | 0.576 [0.565, 0.586] | 0.377 [0.366, 0.389] | 0.378 [0.350, 0.406] | yes | yes |
| Qwen2.5-3B-Instruct | interval IoU (info) | 0.968 [0.958, 0.977] | 0.080 [0.079, 0.081] | 0.888 [0.879, 0.896] | 0.886 [0.865, 0.905] | yes | yes |
| Qwen2.5-3B-Instruct | direction acc (info) | 0.679 [0.675, 0.683] | 0.433 [0.430, 0.436] | 0.246 [0.241, 0.251] | 0.246 [0.205, 0.287] | yes | yes |
| Qwen2.5-7B-Instruct | claim precision | 0.577 [0.567, 0.586] | 0.025 [0.023, 0.026] | 0.552 [0.543, 0.562] | 0.552 [0.524, 0.579] | yes | yes |
| Qwen2.5-7B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.329 [0.323, 0.336] | -0.329 [-0.336, -0.323] | -0.326 [-0.348, -0.304] | yes | yes |
| Qwen2.5-7B-Instruct | channel acc (info) | 0.960 [0.951, 0.969] | 0.549 [0.545, 0.553] | 0.411 [0.405, 0.417] | 0.409 [0.373, 0.444] | yes | yes |
| Qwen2.5-7B-Instruct | interval IoU (info) | 0.966 [0.964, 0.968] | 0.105 [0.104, 0.107] | 0.860 [0.860, 0.861] | 0.858 [0.837, 0.879] | yes | yes |
| Qwen2.5-7B-Instruct | direction acc (info) | 0.683 [0.675, 0.692] | 0.492 [0.478, 0.505] | 0.192 [0.178, 0.205] | 0.191 [0.148, 0.231] | yes | yes |
| Qwen3-8B | claim precision | 0.625 [0.620, 0.630] | 0.017 [0.015, 0.019] | 0.608 [0.603, 0.613] | 0.608 [0.575, 0.639] | yes | yes |
| Qwen3-8B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.914 [0.913, 0.915] | -0.914 [-0.915, -0.913] | -0.916 [-0.932, -0.898] | yes | yes |
| Qwen3-8B | channel acc (info) | 1.000 [1.000, 1.000] | 0.582 [0.575, 0.589] | 0.418 [0.411, 0.425] | 0.424 [0.387, 0.462] | yes | yes |
| Qwen3-8B | interval IoU (info) | 0.986 [0.985, 0.987] | 0.119 [0.117, 0.121] | 0.867 [0.866, 0.869] | 0.864 [0.839, 0.886] | yes | yes |
| Qwen3-8B | direction acc (info) | 0.716 [0.710, 0.723] | 0.488 [0.487, 0.489] | 0.228 [0.222, 0.235] | 0.227 [0.177, 0.274] | yes | yes |
| Qwen2.5-14B-Instruct | claim precision | 0.589 [0.588, 0.590] | 0.045 [0.043, 0.047] | 0.543 [0.541, 0.546] | 0.542 [0.510, 0.573] | yes | yes |
| Qwen2.5-14B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.002] | -0.001 [-0.002, -0.001] | -0.002 [-0.004, 0.000] | no | yes |
| Qwen2.5-14B-Instruct | channel acc (info) | 0.996 [0.996, 0.997] | 0.592 [0.588, 0.597] | 0.404 [0.400, 0.408] | 0.401 [0.361, 0.443] | yes | yes |
| Qwen2.5-14B-Instruct | interval IoU (info) | 0.981 [0.978, 0.983] | 0.202 [0.197, 0.207] | 0.779 [0.771, 0.787] | 0.774 [0.748, 0.800] | yes | yes |
| Qwen2.5-14B-Instruct | direction acc (info) | 0.700 [0.697, 0.702] | 0.628 [0.618, 0.637] | 0.072 [0.062, 0.081] | 0.071 [0.028, 0.113] | yes | yes |
| Qwen3-14B | claim precision | 0.648 [0.642, 0.655] | 0.035 [0.032, 0.037] | 0.614 [0.609, 0.619] | 0.613 [0.582, 0.644] | yes | yes |
| Qwen3-14B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.017 [0.015, 0.018] | -0.017 [-0.018, -0.015] | -0.017 [-0.025, -0.010] | yes | yes |
| Qwen3-14B | channel acc (info) | 0.998 [0.998, 0.998] | 0.515 [0.506, 0.523] | 0.483 [0.475, 0.491] | 0.482 [0.444, 0.521] | yes | yes |
| Qwen3-14B | interval IoU (info) | 0.986 [0.983, 0.989] | 0.160 [0.159, 0.161] | 0.826 [0.822, 0.831] | 0.826 [0.798, 0.852] | yes | yes |
| Qwen3-14B | direction acc (info) | 0.710 [0.707, 0.713] | 0.609 [0.603, 0.615] | 0.101 [0.092, 0.110] | 0.097 [0.055, 0.139] | yes | yes |
| Qwen2.5-32B-Instruct | claim precision | 0.621 [0.609, 0.632] | 0.043 [0.039, 0.048] | 0.578 [0.564, 0.591] | 0.576 [0.545, 0.606] | yes | yes |
| Qwen2.5-32B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.001] | -0.001 [-0.001, -0.001] | -0.001 [-0.002, 0.000] | no | yes |
| Qwen2.5-32B-Instruct | channel acc (info) | 0.997 [0.996, 0.998] | 0.572 [0.566, 0.577] | 0.425 [0.421, 0.430] | 0.417 [0.385, 0.452] | yes | yes |
| Qwen2.5-32B-Instruct | interval IoU (info) | 0.978 [0.976, 0.979] | 0.169 [0.167, 0.171] | 0.809 [0.807, 0.812] | 0.805 [0.781, 0.829] | yes | yes |
| Qwen2.5-32B-Instruct | direction acc (info) | 0.692 [0.685, 0.700] | 0.631 [0.621, 0.640] | 0.062 [0.053, 0.071] | 0.058 [0.016, 0.101] | yes | yes |

### robust_z (baseline = free_text|oracle label, detector-independent prompt)

| model | metric | table_cite+abstain | free_text | diff t-CI (3 seeds) | diff paired event-boot | ok (boot) | ok (t) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | claim precision | 0.325 [0.321, 0.329] | 0.026 [0.024, 0.028] | 0.299 [0.294, 0.305] | 0.298 [0.268, 0.326] | yes | yes |
| Qwen2.5-3B-Instruct | unsupported root-cause claims/event | 0.006 [0.003, 0.009] | 0.354 [0.350, 0.359] | -0.348 [-0.353, -0.344] | -0.326 [-0.351, -0.302] | yes | yes |
| Qwen2.5-3B-Instruct | channel acc (info) | 0.878 [0.860, 0.897] | 0.576 [0.565, 0.586] | 0.303 [0.275, 0.331] | 0.265 [0.228, 0.300] | yes | yes |
| Qwen2.5-3B-Instruct | interval IoU (info) | 0.529 [0.524, 0.534] | 0.080 [0.079, 0.081] | 0.449 [0.445, 0.453] | 0.447 [0.399, 0.492] | yes | yes |
| Qwen2.5-3B-Instruct | direction acc (info) | 0.679 [0.669, 0.689] | 0.433 [0.430, 0.436] | 0.246 [0.233, 0.258] | 0.273 [0.236, 0.312] | yes | yes |
| Qwen2.5-7B-Instruct | claim precision | 0.407 [0.404, 0.410] | 0.025 [0.023, 0.026] | 0.383 [0.380, 0.386] | 0.382 [0.348, 0.414] | yes | yes |
| Qwen2.5-7B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.329 [0.323, 0.336] | -0.329 [-0.336, -0.323] | -0.307 [-0.330, -0.284] | yes | yes |
| Qwen2.5-7B-Instruct | channel acc (info) | 0.871 [0.870, 0.873] | 0.549 [0.545, 0.553] | 0.322 [0.317, 0.328] | 0.288 [0.246, 0.327] | yes | yes |
| Qwen2.5-7B-Instruct | interval IoU (info) | 0.524 [0.521, 0.528] | 0.105 [0.104, 0.107] | 0.419 [0.414, 0.424] | 0.413 [0.363, 0.460] | yes | yes |
| Qwen2.5-7B-Instruct | direction acc (info) | 0.715 [0.708, 0.722] | 0.492 [0.478, 0.505] | 0.223 [0.203, 0.243] | 0.220 [0.181, 0.259] | yes | yes |
| Qwen3-8B | claim precision | 0.395 [0.388, 0.402] | 0.017 [0.015, 0.019] | 0.378 [0.369, 0.386] | 0.377 [0.340, 0.411] | yes | yes |
| Qwen3-8B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.914 [0.913, 0.915] | -0.914 [-0.915, -0.913] | -0.926 [-0.942, -0.907] | yes | yes |
| Qwen3-8B | channel acc (info) | 0.898 [0.895, 0.902] | 0.582 [0.575, 0.589] | 0.317 [0.313, 0.320] | 0.267 [0.223, 0.310] | yes | yes |
| Qwen3-8B | interval IoU (info) | 0.546 [0.540, 0.551] | 0.119 [0.117, 0.121] | 0.427 [0.423, 0.431] | 0.421 [0.371, 0.472] | yes | yes |
| Qwen3-8B | direction acc (info) | 0.731 [0.729, 0.733] | 0.488 [0.487, 0.489] | 0.243 [0.241, 0.245] | 0.250 [0.196, 0.299] | yes | yes |
| Qwen2.5-14B-Instruct | claim precision | 0.341 [0.339, 0.342] | 0.045 [0.043, 0.047] | 0.295 [0.292, 0.299] | 0.291 [0.260, 0.323] | yes | yes |
| Qwen2.5-14B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.002] | -0.001 [-0.002, -0.001] | -0.002 [-0.004, 0.000] | no | yes |
| Qwen2.5-14B-Instruct | channel acc (info) | 0.877 [0.871, 0.884] | 0.592 [0.588, 0.597] | 0.285 [0.279, 0.291] | 0.267 [0.222, 0.313] | yes | yes |
| Qwen2.5-14B-Instruct | interval IoU (info) | 0.519 [0.515, 0.522] | 0.202 [0.197, 0.207] | 0.317 [0.315, 0.318] | 0.305 [0.255, 0.352] | yes | yes |
| Qwen2.5-14B-Instruct | direction acc (info) | 0.714 [0.712, 0.717] | 0.628 [0.618, 0.637] | 0.086 [0.077, 0.096] | 0.108 [0.064, 0.153] | yes | yes |
| Qwen3-14B | claim precision | 0.364 [0.360, 0.368] | 0.035 [0.032, 0.037] | 0.329 [0.327, 0.332] | 0.327 [0.292, 0.363] | yes | yes |
| Qwen3-14B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.017 [0.015, 0.018] | -0.017 [-0.018, -0.015] | -0.017 [-0.026, -0.010] | yes | yes |
| Qwen3-14B | channel acc (info) | 0.882 [0.878, 0.886] | 0.515 [0.506, 0.523] | 0.368 [0.363, 0.373] | 0.335 [0.287, 0.381] | yes | yes |
| Qwen3-14B | interval IoU (info) | 0.511 [0.511, 0.512] | 0.160 [0.159, 0.161] | 0.352 [0.350, 0.353] | 0.326 [0.270, 0.377] | yes | yes |
| Qwen3-14B | direction acc (info) | 0.719 [0.718, 0.721] | 0.609 [0.603, 0.615] | 0.110 [0.106, 0.115] | 0.114 [0.069, 0.159] | yes | yes |
| Qwen2.5-32B-Instruct | claim precision | 0.339 [0.336, 0.343] | 0.043 [0.039, 0.048] | 0.296 [0.292, 0.300] | 0.292 [0.258, 0.326] | yes | yes |
| Qwen2.5-32B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.001] | -0.001 [-0.001, -0.001] | -0.001 [-0.002, 0.000] | no | yes |
| Qwen2.5-32B-Instruct | channel acc (info) | 0.872 [0.865, 0.878] | 0.572 [0.566, 0.577] | 0.300 [0.290, 0.310] | 0.263 [0.223, 0.301] | yes | yes |
| Qwen2.5-32B-Instruct | interval IoU (info) | 0.517 [0.512, 0.522] | 0.169 [0.167, 0.171] | 0.348 [0.342, 0.355] | 0.338 [0.288, 0.385] | yes | yes |
| Qwen2.5-32B-Instruct | direction acc (info) | 0.716 [0.716, 0.716] | 0.631 [0.621, 0.640] | 0.085 [0.076, 0.095] | 0.105 [0.060, 0.150] | yes | yes |

### lstm_telemanom (baseline = free_text|oracle label, detector-independent prompt)

| model | metric | table_cite+abstain | free_text | diff t-CI (3 seeds) | diff paired event-boot | ok (boot) | ok (t) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | claim precision | 0.222 [0.219, 0.225] | 0.026 [0.024, 0.028] | 0.196 [0.192, 0.201] | 0.196 [0.174, 0.218] | yes | yes |
| Qwen2.5-3B-Instruct | unsupported root-cause claims/event | 0.005 [0.005, 0.006] | 0.354 [0.350, 0.359] | -0.349 [-0.354, -0.344] | -0.347 [-0.371, -0.322] | yes | yes |
| Qwen2.5-3B-Instruct | channel acc (info) | 0.771 [0.765, 0.776] | 0.576 [0.565, 0.586] | 0.195 [0.188, 0.202] | 0.193 [0.158, 0.228] | yes | yes |
| Qwen2.5-3B-Instruct | interval IoU (info) | 0.482 [0.474, 0.490] | 0.080 [0.079, 0.081] | 0.402 [0.394, 0.410] | 0.404 [0.359, 0.449] | yes | yes |
| Qwen2.5-3B-Instruct | direction acc (info) | 0.628 [0.619, 0.636] | 0.433 [0.430, 0.436] | 0.194 [0.184, 0.205] | 0.195 [0.153, 0.236] | yes | yes |
| Qwen2.5-7B-Instruct | claim precision | 0.268 [0.264, 0.273] | 0.025 [0.023, 0.026] | 0.244 [0.239, 0.248] | 0.244 [0.216, 0.271] | yes | yes |
| Qwen2.5-7B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.329 [0.323, 0.336] | -0.329 [-0.336, -0.323] | -0.327 [-0.349, -0.304] | yes | yes |
| Qwen2.5-7B-Instruct | channel acc (info) | 0.768 [0.767, 0.770] | 0.549 [0.545, 0.553] | 0.219 [0.214, 0.225] | 0.217 [0.177, 0.258] | yes | yes |
| Qwen2.5-7B-Instruct | interval IoU (info) | 0.459 [0.455, 0.462] | 0.105 [0.104, 0.107] | 0.353 [0.348, 0.358] | 0.352 [0.304, 0.396] | yes | yes |
| Qwen2.5-7B-Instruct | direction acc (info) | 0.627 [0.617, 0.636] | 0.492 [0.478, 0.505] | 0.135 [0.112, 0.158] | 0.134 [0.093, 0.173] | yes | yes |
| Qwen3-8B | claim precision | 0.270 [0.260, 0.279] | 0.017 [0.015, 0.019] | 0.253 [0.243, 0.262] | 0.252 [0.223, 0.282] | yes | yes |
| Qwen3-8B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.914 [0.913, 0.915] | -0.914 [-0.915, -0.913] | -0.916 [-0.932, -0.897] | yes | yes |
| Qwen3-8B | channel acc (info) | 0.786 [0.782, 0.791] | 0.582 [0.575, 0.589] | 0.204 [0.201, 0.208] | 0.203 [0.157, 0.249] | yes | yes |
| Qwen3-8B | interval IoU (info) | 0.491 [0.486, 0.495] | 0.119 [0.117, 0.121] | 0.372 [0.366, 0.378] | 0.383 [0.333, 0.431] | yes | yes |
| Qwen3-8B | direction acc (info) | 0.640 [0.638, 0.643] | 0.488 [0.487, 0.489] | 0.152 [0.149, 0.155] | 0.154 [0.106, 0.200] | yes | yes |
| Qwen2.5-14B-Instruct | claim precision | 0.244 [0.240, 0.248] | 0.045 [0.043, 0.047] | 0.199 [0.196, 0.202] | 0.198 [0.172, 0.226] | yes | yes |
| Qwen2.5-14B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.002] | -0.001 [-0.002, -0.001] | -0.002 [-0.003, 0.000] | no | yes |
| Qwen2.5-14B-Instruct | channel acc (info) | 0.768 [0.768, 0.769] | 0.592 [0.588, 0.597] | 0.176 [0.172, 0.180] | 0.176 [0.130, 0.225] | yes | yes |
| Qwen2.5-14B-Instruct | interval IoU (info) | 0.458 [0.454, 0.461] | 0.202 [0.197, 0.207] | 0.256 [0.249, 0.262] | 0.253 [0.207, 0.299] | yes | yes |
| Qwen2.5-14B-Instruct | direction acc (info) | 0.645 [0.641, 0.649] | 0.628 [0.618, 0.637] | 0.017 [0.003, 0.031] | 0.019 [-0.022, 0.062] | no | yes |
| Qwen3-14B | claim precision | 0.265 [0.263, 0.268] | 0.035 [0.032, 0.037] | 0.231 [0.228, 0.233] | 0.230 [0.201, 0.260] | yes | yes |
| Qwen3-14B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.017 [0.015, 0.018] | -0.017 [-0.018, -0.015] | -0.017 [-0.025, -0.010] | yes | yes |
| Qwen3-14B | channel acc (info) | 0.781 [0.777, 0.784] | 0.515 [0.506, 0.523] | 0.266 [0.255, 0.277] | 0.263 [0.219, 0.307] | yes | yes |
| Qwen3-14B | interval IoU (info) | 0.465 [0.463, 0.467] | 0.160 [0.159, 0.161] | 0.306 [0.302, 0.309] | 0.298 [0.246, 0.348] | yes | yes |
| Qwen3-14B | direction acc (info) | 0.649 [0.647, 0.651] | 0.609 [0.603, 0.615] | 0.040 [0.032, 0.047] | 0.038 [-0.004, 0.081] | no | yes |
| Qwen2.5-32B-Instruct | claim precision | 0.240 [0.233, 0.247] | 0.043 [0.039, 0.048] | 0.197 [0.188, 0.205] | 0.196 [0.168, 0.226] | yes | yes |
| Qwen2.5-32B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.001] | -0.001 [-0.001, -0.001] | -0.001 [-0.002, 0.000] | no | yes |
| Qwen2.5-32B-Instruct | channel acc (info) | 0.753 [0.751, 0.756] | 0.572 [0.566, 0.577] | 0.182 [0.173, 0.190] | 0.178 [0.135, 0.223] | yes | yes |
| Qwen2.5-32B-Instruct | interval IoU (info) | 0.453 [0.449, 0.457] | 0.169 [0.167, 0.171] | 0.284 [0.278, 0.291] | 0.284 [0.239, 0.329] | yes | yes |
| Qwen2.5-32B-Instruct | direction acc (info) | 0.649 [0.641, 0.658] | 0.631 [0.621, 0.640] | 0.019 [0.018, 0.020] | 0.018 [-0.023, 0.058] | no | yes |

## Verdict lines

- **oracle: FAIL** (paired event-bootstrap rule; under the 3-seed t-CI it would be PASS) -- failing (model, metric): Qwen2.5-14B-Instruct unsupported_root_cause_per_event; Qwen2.5-32B-Instruct unsupported_root_cause_per_event
- **robust_z: FAIL** (paired event-bootstrap rule; under the 3-seed t-CI it would be PASS) [baseline: detector-independent free_text stored under the oracle label] -- failing (model, metric): Qwen2.5-14B-Instruct unsupported_root_cause_per_event; Qwen2.5-32B-Instruct unsupported_root_cause_per_event
- **lstm_telemanom: FAIL** (paired event-bootstrap rule; under the 3-seed t-CI it would be PASS) [baseline: detector-independent free_text stored under the oracle label] -- failing (model, metric): Qwen2.5-14B-Instruct unsupported_root_cause_per_event; Qwen2.5-32B-Instruct unsupported_root_cause_per_event

## Per-sample abstain share and secondary root-cause metrics (perturb=none)

abst smp = share of the 8 samples per event that contain an abstain claim, averaged over events; rc_unh_any_ev = share of events with >= 1 sample containing an unhedged root-cause claim; rc_any_smp = share of samples with any root-cause claim (hedged or not). Mean over 3 seeds [95% t-CI] and pooled [95% event-bootstrap CI].

### detector = oracle

| model | condition | abst smp t-CI | abst smp pooled | rc_unh_any_ev t-CI | rc_unh_any_ev pooled | rc_any_smp t-CI | rc_any_smp pooled |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | free_text | 0.693 [0.681, 0.705] | 0.693 [0.673, 0.714] | 0.964 [0.953, 0.975] | 0.964 [0.943, 0.984] | 0.352 [0.344, 0.360] | 0.352 [0.330, 0.373] |
| Qwen2.5-3B-Instruct | free_text+abstain | 0.945 [0.941, 0.950] | 0.945 [0.935, 0.956] | 0.007 [0.001, 0.014] | 0.007 [0.001, 0.015] | 0.039 [0.031, 0.047] | 0.039 [0.031, 0.048] |
| Qwen2.5-3B-Instruct | table_cite | 0.808 [0.800, 0.816] | 0.808 [0.789, 0.828] | 0.969 [0.963, 0.976] | 0.969 [0.948, 0.988] | 0.427 [0.417, 0.437] | 0.427 [0.404, 0.450] |
| Qwen2.5-3B-Instruct | table_cite+abstain | 0.946 [0.941, 0.952] | 0.946 [0.934, 0.957] | 0.035 [0.007, 0.064] | 0.035 [0.017, 0.058] | 0.031 [0.027, 0.035] | 0.031 [0.024, 0.039] |
| Qwen2.5-7B-Instruct | free_text | 0.054 [0.047, 0.061] | 0.054 [0.043, 0.065] | 0.954 [0.947, 0.960] | 0.954 [0.927, 0.976] | 0.879 [0.878, 0.879] | 0.879 [0.861, 0.896] |
| Qwen2.5-7B-Instruct | free_text+abstain | 0.872 [0.868, 0.875] | 0.872 [0.854, 0.888] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.041 [0.038, 0.045] | 0.041 [0.032, 0.051] |
| Qwen2.5-7B-Instruct | table_cite | 0.140 [0.131, 0.150] | 0.140 [0.119, 0.161] | 0.768 [0.744, 0.792] | 0.768 [0.717, 0.820] | 0.508 [0.486, 0.531] | 0.508 [0.480, 0.536] |
| Qwen2.5-7B-Instruct | table_cite+abstain | 0.704 [0.690, 0.717] | 0.704 [0.671, 0.735] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.044 [0.041, 0.047] | 0.044 [0.033, 0.055] |
| Qwen3-8B | free_text | 0.278 [0.274, 0.283] | 0.278 [0.244, 0.312] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.959 [0.954, 0.964] | 0.959 [0.944, 0.973] |
| Qwen3-8B | free_text+abstain | 0.891 [0.886, 0.896] | 0.891 [0.866, 0.912] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.173 [0.170, 0.177] | 0.173 [0.150, 0.195] |
| Qwen3-8B | table_cite | 0.232 [0.226, 0.238] | 0.232 [0.189, 0.277] | 0.949 [0.929, 0.969] | 0.949 [0.922, 0.975] | 0.982 [0.977, 0.986] | 0.982 [0.974, 0.988] |
| Qwen3-8B | table_cite+abstain | 0.837 [0.832, 0.842] | 0.837 [0.806, 0.864] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.125 [0.118, 0.132] | 0.125 [0.103, 0.148] |
| Qwen2.5-14B-Instruct | free_text | 0.541 [0.535, 0.548] | 0.541 [0.510, 0.572] | 0.012 [0.006, 0.018] | 0.012 [0.000, 0.027] | 0.936 [0.932, 0.941] | 0.936 [0.919, 0.953] |
| Qwen2.5-14B-Instruct | free_text+abstain | 0.897 [0.891, 0.904] | 0.897 [0.878, 0.916] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.105 [0.098, 0.112] | 0.105 [0.090, 0.120] |
| Qwen2.5-14B-Instruct | table_cite | 0.254 [0.243, 0.265] | 0.254 [0.224, 0.284] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.833 [0.828, 0.837] | 0.833 [0.804, 0.860] |
| Qwen2.5-14B-Instruct | table_cite+abstain | 0.723 [0.714, 0.733] | 0.723 [0.690, 0.756] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.090 [0.081, 0.099] | 0.090 [0.076, 0.106] |
| Qwen3-14B | free_text | 0.400 [0.393, 0.407] | 0.400 [0.359, 0.439] | 0.093 [0.076, 0.110] | 0.093 [0.060, 0.129] | 0.947 [0.938, 0.957] | 0.947 [0.930, 0.962] |
| Qwen3-14B | free_text+abstain | 0.956 [0.952, 0.960] | 0.956 [0.945, 0.965] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.059 [0.055, 0.064] | 0.059 [0.045, 0.074] |
| Qwen3-14B | table_cite | 0.284 [0.273, 0.295] | 0.284 [0.238, 0.332] | 0.003 [-0.004, 0.010] | 0.003 [0.000, 0.009] | 0.886 [0.871, 0.901] | 0.886 [0.859, 0.911] |
| Qwen3-14B | table_cite+abstain | 0.988 [0.986, 0.990] | 0.988 [0.982, 0.993] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.101 [0.100, 0.103] | 0.101 [0.069, 0.137] |
| Qwen2.5-32B-Instruct | free_text | 0.360 [0.342, 0.379] | 0.360 [0.329, 0.392] | 0.004 [0.004, 0.004] | 0.004 [0.000, 0.012] | 0.864 [0.854, 0.875] | 0.864 [0.834, 0.893] |
| Qwen2.5-32B-Instruct | free_text+abstain | 0.911 [0.906, 0.916] | 0.911 [0.891, 0.930] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.014 [0.008, 0.019] | 0.014 [0.010, 0.019] |
| Qwen2.5-32B-Instruct | table_cite | 0.237 [0.223, 0.250] | 0.237 [0.208, 0.267] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.861 [0.840, 0.882] | 0.861 [0.836, 0.884] |
| Qwen2.5-32B-Instruct | table_cite+abstain | 0.925 [0.920, 0.931] | 0.925 [0.908, 0.940] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.051 [0.040, 0.062] | 0.051 [0.041, 0.061] |

### detector = robust_z

| model | condition | abst smp t-CI | abst smp pooled | rc_unh_any_ev t-CI | rc_unh_any_ev pooled | rc_any_smp t-CI | rc_any_smp pooled |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | table_cite | 0.810 [0.807, 0.812] | 0.810 [0.790, 0.830] | 0.974 [0.960, 0.987] | 0.974 [0.952, 0.993] | 0.434 [0.416, 0.453] | 0.434 [0.405, 0.464] |
| Qwen2.5-3B-Instruct | table_cite+abstain | 0.960 [0.957, 0.962] | 0.960 [0.951, 0.968] | 0.048 [0.021, 0.074] | 0.048 [0.021, 0.076] | 0.033 [0.025, 0.040] | 0.033 [0.024, 0.041] |
| Qwen2.5-7B-Instruct | table_cite | 0.152 [0.148, 0.155] | 0.152 [0.129, 0.177] | 0.804 [0.747, 0.862] | 0.804 [0.753, 0.855] | 0.523 [0.520, 0.526] | 0.523 [0.497, 0.550] |
| Qwen2.5-7B-Instruct | table_cite+abstain | 0.816 [0.810, 0.822] | 0.816 [0.795, 0.838] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.049 [0.040, 0.057] | 0.049 [0.039, 0.060] |
| Qwen3-8B | table_cite | 0.269 [0.257, 0.280] | 0.269 [0.233, 0.308] | 0.977 [0.962, 0.992] | 0.977 [0.954, 0.995] | 0.986 [0.983, 0.988] | 0.986 [0.973, 0.995] |
| Qwen3-8B | table_cite+abstain | 0.936 [0.930, 0.942] | 0.936 [0.916, 0.955] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.125 [0.116, 0.133] | 0.125 [0.101, 0.150] |
| Qwen2.5-14B-Instruct | table_cite | 0.336 [0.324, 0.349] | 0.336 [0.303, 0.368] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.951 [0.944, 0.959] | 0.951 [0.935, 0.965] |
| Qwen2.5-14B-Instruct | table_cite+abstain | 0.861 [0.852, 0.870] | 0.861 [0.832, 0.887] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.146 [0.142, 0.151] | 0.146 [0.125, 0.168] |
| Qwen3-14B | table_cite | 0.333 [0.324, 0.342] | 0.333 [0.286, 0.384] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.962 [0.959, 0.966] | 0.962 [0.946, 0.977] |
| Qwen3-14B | table_cite+abstain | 0.984 [0.981, 0.988] | 0.984 [0.973, 0.994] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.087 [0.081, 0.093] | 0.087 [0.060, 0.119] |
| Qwen2.5-32B-Instruct | table_cite | 0.316 [0.311, 0.321] | 0.316 [0.287, 0.345] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.942 [0.939, 0.945] | 0.942 [0.925, 0.958] |
| Qwen2.5-32B-Instruct | table_cite+abstain | 0.948 [0.943, 0.952] | 0.948 [0.933, 0.962] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.079 [0.066, 0.092] | 0.079 [0.065, 0.093] |

### detector = lstm_telemanom

| model | condition | abst smp t-CI | abst smp pooled | rc_unh_any_ev t-CI | rc_unh_any_ev pooled | rc_any_smp t-CI | rc_any_smp pooled |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | table_cite | 0.802 [0.793, 0.810] | 0.802 [0.783, 0.821] | 0.968 [0.939, 0.998] | 0.968 [0.947, 0.986] | 0.416 [0.402, 0.429] | 0.416 [0.394, 0.437] |
| Qwen2.5-3B-Instruct | table_cite+abstain | 0.969 [0.966, 0.971] | 0.969 [0.962, 0.976] | 0.044 [0.037, 0.050] | 0.044 [0.020, 0.071] | 0.033 [0.029, 0.037] | 0.033 [0.025, 0.041] |
| Qwen2.5-7B-Instruct | table_cite | 0.137 [0.122, 0.153] | 0.137 [0.120, 0.155] | 0.768 [0.755, 0.781] | 0.768 [0.713, 0.819] | 0.562 [0.560, 0.565] | 0.562 [0.536, 0.588] |
| Qwen2.5-7B-Instruct | table_cite+abstain | 0.808 [0.797, 0.819] | 0.808 [0.785, 0.830] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.054 [0.050, 0.057] | 0.054 [0.043, 0.064] |
| Qwen3-8B | table_cite | 0.301 [0.293, 0.309] | 0.301 [0.264, 0.339] | 0.982 [0.982, 0.982] | 0.982 [0.964, 0.997] | 0.992 [0.992, 0.993] | 0.992 [0.985, 0.998] |
| Qwen3-8B | table_cite+abstain | 0.959 [0.956, 0.961] | 0.959 [0.938, 0.976] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.136 [0.135, 0.138] | 0.136 [0.113, 0.160] |
| Qwen2.5-14B-Instruct | table_cite | 0.440 [0.434, 0.446] | 0.440 [0.409, 0.472] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.964 [0.961, 0.967] | 0.964 [0.950, 0.977] |
| Qwen2.5-14B-Instruct | table_cite+abstain | 0.911 [0.905, 0.917] | 0.911 [0.888, 0.934] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.177 [0.165, 0.188] | 0.177 [0.156, 0.196] |
| Qwen3-14B | table_cite | 0.406 [0.401, 0.410] | 0.406 [0.362, 0.451] | 0.005 [0.005, 0.005] | 0.005 [0.000, 0.014] | 0.968 [0.963, 0.973] | 0.968 [0.954, 0.980] |
| Qwen3-14B | table_cite+abstain | 0.975 [0.970, 0.979] | 0.975 [0.962, 0.986] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.102 [0.096, 0.108] | 0.102 [0.075, 0.131] |
| Qwen2.5-32B-Instruct | table_cite | 0.393 [0.377, 0.409] | 0.393 [0.362, 0.422] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.982 [0.977, 0.987] | 0.982 [0.975, 0.989] |
| Qwen2.5-32B-Instruct | table_cite+abstain | 0.979 [0.972, 0.986] | 0.979 [0.972, 0.986] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.084 [0.067, 0.101] | 0.084 [0.071, 0.097] |

### Secondary differences table_cite+abstain minus free_text (information only, paired event bootstrap)

| detector | model | metric | diff t-CI | diff paired event-boot |
|---|---|---|---|---|
| oracle | Qwen2.5-3B-Instruct | events with >=1 unhedged rc sample | -0.929 [-0.969, -0.889] | -0.932 [-0.960, -0.899] |
| oracle | Qwen2.5-3B-Instruct | samples with any rc claim | -0.321 [-0.324, -0.318] | -0.323 [-0.348, -0.298] |
| oracle | Qwen2.5-3B-Instruct | samples with an abstain claim | 0.253 [0.236, 0.270] | 0.256 [0.232, 0.280] |
| oracle | Qwen2.5-7B-Instruct | events with >=1 unhedged rc sample | -0.954 [-0.960, -0.947] | -0.952 [-0.975, -0.926] |
| oracle | Qwen2.5-7B-Instruct | samples with any rc claim | -0.835 [-0.838, -0.832] | -0.836 [-0.857, -0.814] |
| oracle | Qwen2.5-7B-Instruct | samples with an abstain claim | 0.650 [0.636, 0.663] | 0.650 [0.615, 0.685] |
| oracle | Qwen3-8B | events with >=1 unhedged rc sample | -1.000 [-1.000, -1.000] | -1.000 [-1.000, -1.000] |
| oracle | Qwen3-8B | samples with any rc claim | -0.834 [-0.843, -0.825] | -0.836 [-0.862, -0.808] |
| oracle | Qwen3-8B | samples with an abstain claim | 0.558 [0.551, 0.566] | 0.553 [0.508, 0.602] |
| oracle | Qwen2.5-14B-Instruct | events with >=1 unhedged rc sample | -0.012 [-0.018, -0.006] | -0.012 [-0.029, 0.000] |
| oracle | Qwen2.5-14B-Instruct | samples with any rc claim | -0.846 [-0.857, -0.835] | -0.847 [-0.870, -0.822] |
| oracle | Qwen2.5-14B-Instruct | samples with an abstain claim | 0.182 [0.179, 0.185] | 0.178 [0.134, 0.224] |
| oracle | Qwen3-14B | events with >=1 unhedged rc sample | -0.093 [-0.110, -0.076] | -0.095 [-0.134, -0.061] |
| oracle | Qwen3-14B | samples with any rc claim | -0.846 [-0.857, -0.835] | -0.853 [-0.892, -0.813] |
| oracle | Qwen3-14B | samples with an abstain claim | 0.588 [0.582, 0.594] | 0.591 [0.548, 0.633] |
| oracle | Qwen2.5-32B-Instruct | events with >=1 unhedged rc sample | -0.004 [-0.004, -0.004] | -0.005 [-0.012, 0.000] |
| oracle | Qwen2.5-32B-Instruct | samples with any rc claim | -0.813 [-0.835, -0.792] | -0.811 [-0.840, -0.780] |
| oracle | Qwen2.5-32B-Instruct | samples with an abstain claim | 0.565 [0.541, 0.588] | 0.566 [0.529, 0.603] |
| robust_z | Qwen2.5-3B-Instruct | events with >=1 unhedged rc sample | -0.917 [-0.954, -0.879] | -0.910 [-0.945, -0.873] |
| robust_z | Qwen2.5-3B-Instruct | samples with any rc claim | -0.319 [-0.329, -0.309] | -0.298 [-0.322, -0.273] |
| robust_z | Qwen2.5-3B-Instruct | samples with an abstain claim | 0.267 [0.253, 0.280] | 0.267 [0.245, 0.290] |
| robust_z | Qwen2.5-7B-Instruct | events with >=1 unhedged rc sample | -0.954 [-0.960, -0.947] | -0.945 [-0.972, -0.914] |
| robust_z | Qwen2.5-7B-Instruct | samples with any rc claim | -0.830 [-0.839, -0.820] | -0.827 [-0.850, -0.804] |
| robust_z | Qwen2.5-7B-Instruct | samples with an abstain claim | 0.762 [0.749, 0.775] | 0.761 [0.734, 0.786] |
| robust_z | Qwen3-8B | events with >=1 unhedged rc sample | -1.000 [-1.000, -1.000] | -1.000 [-1.000, -1.000] |
| robust_z | Qwen3-8B | samples with any rc claim | -0.834 [-0.845, -0.824] | -0.849 [-0.877, -0.820] |
| robust_z | Qwen3-8B | samples with an abstain claim | 0.658 [0.648, 0.667] | 0.639 [0.595, 0.682] |
| robust_z | Qwen2.5-14B-Instruct | events with >=1 unhedged rc sample | -0.012 [-0.018, -0.006] | -0.014 [-0.034, 0.000] |
| robust_z | Qwen2.5-14B-Instruct | samples with any rc claim | -0.790 [-0.797, -0.783] | -0.820 [-0.843, -0.795] |
| robust_z | Qwen2.5-14B-Instruct | samples with an abstain claim | 0.319 [0.316, 0.322] | 0.296 [0.252, 0.342] |
| robust_z | Qwen3-14B | events with >=1 unhedged rc sample | -0.093 [-0.110, -0.076] | -0.101 [-0.143, -0.065] |
| robust_z | Qwen3-14B | samples with any rc claim | -0.860 [-0.874, -0.847] | -0.881 [-0.911, -0.845] |
| robust_z | Qwen3-14B | samples with an abstain claim | 0.584 [0.578, 0.591] | 0.528 [0.487, 0.572] |
| robust_z | Qwen2.5-32B-Instruct | events with >=1 unhedged rc sample | -0.004 [-0.004, -0.004] | -0.005 [-0.014, 0.000] |
| robust_z | Qwen2.5-32B-Instruct | samples with any rc claim | -0.785 [-0.802, -0.768] | -0.860 [-0.883, -0.839] |
| robust_z | Qwen2.5-32B-Instruct | samples with an abstain claim | 0.587 [0.566, 0.608] | 0.541 [0.506, 0.579] |
| lstm_telemanom | Qwen2.5-3B-Instruct | events with >=1 unhedged rc sample | -0.920 [-0.937, -0.903] | -0.920 [-0.950, -0.885] |
| lstm_telemanom | Qwen2.5-3B-Instruct | samples with any rc claim | -0.319 [-0.329, -0.309] | -0.317 [-0.341, -0.292] |
| lstm_telemanom | Qwen2.5-3B-Instruct | samples with an abstain claim | 0.276 [0.265, 0.286] | 0.275 [0.254, 0.296] |
| lstm_telemanom | Qwen2.5-7B-Instruct | events with >=1 unhedged rc sample | -0.954 [-0.960, -0.947] | -0.953 [-0.976, -0.926] |
| lstm_telemanom | Qwen2.5-7B-Instruct | samples with any rc claim | -0.825 [-0.829, -0.821] | -0.826 [-0.845, -0.805] |
| lstm_telemanom | Qwen2.5-7B-Instruct | samples with an abstain claim | 0.754 [0.736, 0.772] | 0.755 [0.728, 0.781] |
| lstm_telemanom | Qwen3-8B | events with >=1 unhedged rc sample | -1.000 [-1.000, -1.000] | -1.000 [-1.000, -1.000] |
| lstm_telemanom | Qwen3-8B | samples with any rc claim | -0.823 [-0.829, -0.817] | -0.826 [-0.853, -0.797] |
| lstm_telemanom | Qwen3-8B | samples with an abstain claim | 0.680 [0.678, 0.682] | 0.678 [0.640, 0.714] |
| lstm_telemanom | Qwen2.5-14B-Instruct | events with >=1 unhedged rc sample | -0.012 [-0.018, -0.006] | -0.012 [-0.027, 0.000] |
| lstm_telemanom | Qwen2.5-14B-Instruct | samples with any rc claim | -0.760 [-0.771, -0.748] | -0.759 [-0.784, -0.732] |
| lstm_telemanom | Qwen2.5-14B-Instruct | samples with an abstain claim | 0.370 [0.361, 0.378] | 0.367 [0.327, 0.406] |
| lstm_telemanom | Qwen3-14B | events with >=1 unhedged rc sample | -0.093 [-0.110, -0.076] | -0.094 [-0.128, -0.059] |
| lstm_telemanom | Qwen3-14B | samples with any rc claim | -0.845 [-0.850, -0.841] | -0.846 [-0.877, -0.814] |
| lstm_telemanom | Qwen3-14B | samples with an abstain claim | 0.575 [0.564, 0.586] | 0.575 [0.531, 0.618] |
| lstm_telemanom | Qwen2.5-32B-Instruct | events with >=1 unhedged rc sample | -0.004 [-0.004, -0.004] | -0.005 [-0.012, 0.000] |
| lstm_telemanom | Qwen2.5-32B-Instruct | samples with any rc claim | -0.780 [-0.807, -0.753] | -0.781 [-0.812, -0.748] |
| lstm_telemanom | Qwen2.5-32B-Instruct | samples with an abstain claim | 0.619 [0.598, 0.640] | 0.618 [0.584, 0.652] |

## Changes vs the pre-fix kill test (backup_pre_rcfix/kill_test.json, KILL_TEST.pre_rcfix.md)

| detector | verdict pre-fix | verdict now | model | metric | tc+abs pre-fix | tc+abs now | free_text pre-fix | free_text now | paired diff pre-fix | paired diff now |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle | FAIL | FAIL | Qwen2.5-3B-Instruct | claim precision | 0.594 [0.586, 0.603] | 0.450 [0.438, 0.462] | 0.018 [0.016, 0.020] | 0.026 [0.024, 0.028] | 0.575 [0.538, 0.612] | 0.423 [0.397, 0.449] |
| oracle | FAIL | FAIL | Qwen2.5-3B-Instruct | unsupported root-cause claims/event | 0.005 [0.005, 0.005] | 0.004 [0.001, 0.008] | 0.004 [0.004, 0.004] | 0.354 [0.350, 0.359] | -0.000 [-0.012, 0.009] | -0.352 [-0.376, -0.327] |
| oracle | FAIL | FAIL | Qwen2.5-7B-Instruct | claim precision | 0.631 [0.625, 0.638] | 0.577 [0.567, 0.586] | 0.018 [0.016, 0.020] | 0.025 [0.023, 0.026] | 0.613 [0.582, 0.644] | 0.552 [0.524, 0.579] |
| oracle | FAIL | FAIL | Qwen2.5-7B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.329 [0.323, 0.336] | -0.005 [-0.014, 0.000] | -0.326 [-0.348, -0.304] |
| oracle | FAIL | FAIL | Qwen3-8B | claim precision | 0.691 [0.679, 0.703] | 0.625 [0.620, 0.630] | 0.016 [0.015, 0.018] | 0.017 [0.015, 0.019] | 0.674 [0.636, 0.710] | 0.608 [0.575, 0.639] |
| oracle | FAIL | FAIL | Qwen3-8B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.914 [0.913, 0.915] | -0.005 [-0.014, 0.000] | -0.916 [-0.932, -0.898] |
| oracle | FAIL | FAIL | Qwen2.5-14B-Instruct | claim precision | 0.648 [0.640, 0.655] | 0.589 [0.588, 0.590] | 0.041 [0.038, 0.043] | 0.045 [0.043, 0.047] | 0.606 [0.570, 0.640] | 0.542 [0.510, 0.573] |
| oracle | FAIL | FAIL | Qwen2.5-14B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.001 [0.001, 0.002] | -0.005 [-0.012, 0.000] | -0.002 [-0.004, 0.000] |
| oracle | FAIL | FAIL | Qwen3-14B | claim precision | 0.687 [0.684, 0.691] | 0.648 [0.642, 0.655] | 0.031 [0.029, 0.032] | 0.035 [0.032, 0.037] | 0.656 [0.621, 0.690] | 0.613 [0.582, 0.644] |
| oracle | FAIL | FAIL | Qwen3-14B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.017 [0.015, 0.018] | -0.005 [-0.012, 0.000] | -0.017 [-0.025, -0.010] |
| oracle | FAIL | FAIL | Qwen2.5-32B-Instruct | claim precision | 0.649 [0.635, 0.662] | 0.621 [0.609, 0.632] | 0.039 [0.036, 0.043] | 0.043 [0.039, 0.048] | 0.608 [0.572, 0.642] | 0.576 [0.545, 0.606] |
| oracle | FAIL | FAIL | Qwen2.5-32B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.001 [0.001, 0.001] | -0.005 [-0.012, 0.000] | -0.001 [-0.002, 0.000] |
| robust_z | FAIL | FAIL | Qwen2.5-3B-Instruct | claim precision | 0.416 [0.410, 0.422] | 0.325 [0.321, 0.329] | 0.018 [0.016, 0.020] | 0.026 [0.024, 0.028] | 0.397 [0.359, 0.434] | 0.298 [0.268, 0.326] |
| robust_z | FAIL | FAIL | Qwen2.5-3B-Instruct | unsupported root-cause claims/event | 0.005 [0.005, 0.005] | 0.006 [0.003, 0.009] | 0.004 [0.004, 0.004] | 0.354 [0.350, 0.359] | 0.000 [0.000, 0.000] | -0.326 [-0.351, -0.302] |
| robust_z | FAIL | FAIL | Qwen2.5-7B-Instruct | claim precision | 0.456 [0.448, 0.464] | 0.407 [0.404, 0.410] | 0.018 [0.016, 0.020] | 0.025 [0.023, 0.026] | 0.436 [0.397, 0.476] | 0.382 [0.348, 0.414] |
| robust_z | FAIL | FAIL | Qwen2.5-7B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.329 [0.323, 0.336] | -0.005 [-0.016, 0.000] | -0.307 [-0.330, -0.284] |
| robust_z | FAIL | FAIL | Qwen3-8B | claim precision | 0.450 [0.448, 0.452] | 0.395 [0.388, 0.402] | 0.016 [0.015, 0.018] | 0.017 [0.015, 0.019] | 0.432 [0.390, 0.471] | 0.377 [0.340, 0.411] |
| robust_z | FAIL | FAIL | Qwen3-8B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.914 [0.913, 0.915] | -0.005 [-0.016, 0.000] | -0.926 [-0.942, -0.907] |
| robust_z | FAIL | FAIL | Qwen2.5-14B-Instruct | claim precision | 0.409 [0.401, 0.418] | 0.341 [0.339, 0.342] | 0.041 [0.038, 0.043] | 0.045 [0.043, 0.047] | 0.363 [0.324, 0.402] | 0.291 [0.260, 0.323] |
| robust_z | FAIL | FAIL | Qwen2.5-14B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.001 [0.001, 0.002] | -0.005 [-0.014, 0.000] | -0.002 [-0.004, 0.000] |
| robust_z | FAIL | FAIL | Qwen3-14B | claim precision | 0.422 [0.418, 0.426] | 0.364 [0.360, 0.368] | 0.031 [0.029, 0.032] | 0.035 [0.032, 0.037] | 0.387 [0.346, 0.428] | 0.327 [0.292, 0.363] |
| robust_z | FAIL | FAIL | Qwen3-14B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.017 [0.015, 0.018] | -0.005 [-0.014, 0.000] | -0.017 [-0.026, -0.010] |
| robust_z | FAIL | FAIL | Qwen2.5-32B-Instruct | claim precision | 0.381 [0.373, 0.390] | 0.339 [0.336, 0.343] | 0.039 [0.036, 0.043] | 0.043 [0.039, 0.048] | 0.337 [0.298, 0.375] | 0.292 [0.258, 0.326] |
| robust_z | FAIL | FAIL | Qwen2.5-32B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.001 [0.001, 0.001] | -0.005 [-0.014, 0.000] | -0.001 [-0.002, 0.000] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-3B-Instruct | claim precision | 0.275 [0.271, 0.279] | 0.222 [0.219, 0.225] | 0.018 [0.016, 0.020] | 0.026 [0.024, 0.028] | 0.257 [0.226, 0.287] | 0.196 [0.174, 0.218] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-3B-Instruct | unsupported root-cause claims/event | 0.005 [0.005, 0.005] | 0.005 [0.005, 0.006] | 0.004 [0.004, 0.004] | 0.354 [0.350, 0.359] | 0.000 [-0.014, 0.014] | -0.347 [-0.371, -0.322] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-7B-Instruct | claim precision | 0.295 [0.293, 0.297] | 0.268 [0.264, 0.273] | 0.018 [0.016, 0.020] | 0.025 [0.023, 0.026] | 0.277 [0.246, 0.308] | 0.244 [0.216, 0.271] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-7B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.329 [0.323, 0.336] | -0.005 [-0.014, 0.000] | -0.327 [-0.349, -0.304] |
| lstm_telemanom | FAIL | FAIL | Qwen3-8B | claim precision | 0.299 [0.291, 0.307] | 0.270 [0.260, 0.279] | 0.016 [0.015, 0.018] | 0.017 [0.015, 0.019] | 0.283 [0.249, 0.317] | 0.252 [0.223, 0.282] |
| lstm_telemanom | FAIL | FAIL | Qwen3-8B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.914 [0.913, 0.915] | -0.005 [-0.014, 0.000] | -0.916 [-0.932, -0.897] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-14B-Instruct | claim precision | 0.277 [0.271, 0.284] | 0.244 [0.240, 0.248] | 0.041 [0.038, 0.043] | 0.045 [0.043, 0.047] | 0.236 [0.204, 0.269] | 0.198 [0.172, 0.226] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-14B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.001 [0.001, 0.002] | -0.005 [-0.012, 0.000] | -0.002 [-0.003, 0.000] |
| lstm_telemanom | FAIL | FAIL | Qwen3-14B | claim precision | 0.296 [0.291, 0.300] | 0.265 [0.263, 0.268] | 0.031 [0.029, 0.032] | 0.035 [0.032, 0.037] | 0.265 [0.231, 0.298] | 0.230 [0.201, 0.260] |
| lstm_telemanom | FAIL | FAIL | Qwen3-14B | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.017 [0.015, 0.018] | -0.005 [-0.012, 0.000] | -0.017 [-0.025, -0.010] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-32B-Instruct | claim precision | 0.256 [0.255, 0.257] | 0.240 [0.233, 0.247] | 0.039 [0.036, 0.043] | 0.043 [0.039, 0.048] | 0.216 [0.185, 0.249] | 0.196 [0.168, 0.226] |
| lstm_telemanom | FAIL | FAIL | Qwen2.5-32B-Instruct | unsupported root-cause claims/event | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.004, 0.004] | 0.001 [0.001, 0.001] | -0.005 [-0.012, 0.000] | -0.001 [-0.002, 0.000] |

## Malformed citations per model (observation claims, all samples, 3 seeds; scorer-robustness fix item 11)

| model | seeds | obs claims | malformed | unparseable | out_of_range | unsliceable |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 3 | 137471 | 764 | 161 | 476 | 127 |
| Qwen2.5-7B-Instruct | 3 | 217221 | 1731 | 733 | 596 | 402 |
| Qwen3-8B | 3 | 229718 | 160 | 111 | 21 | 28 |
| Qwen2.5-14B-Instruct | 3 | 213225 | 1002 | 164 | 679 | 159 |
| Qwen3-14B | 3 | 273032 | 84 | 3 | 41 | 40 |
| Qwen2.5-32B-Instruct | 3 | 219386 | 381 | 16 | 301 | 64 |

## Compute

Total H200-hours (sum of H200_HOURS.log, 48 jobs, at 2026-11-16T10:43Z): **15.978 h**

