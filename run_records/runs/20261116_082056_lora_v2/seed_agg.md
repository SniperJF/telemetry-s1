# Across-seed aggregation: 20261116_082056_lora_v2

indep_sum files: 6; seeds per model: {"Qwen2.5-3B-Instruct-lora-sft-v2": [0, 1, 2], "Qwen2.5-7B-Instruct-lora-sft-v2": [0, 1, 2]}
abstain_event_rate source: indep_sum (clustered_score rcfix scorer, PREREG_DEVIATIONS item 15; same parser/definition as abstain_recount.json) (PREREG_DEVIATIONS item 14)

t = 95% t-interval over per-seed means (df=n_seeds-1); pooled = 95% percentile bootstrap over events of the seed-averaged per-event metric (2000 resamples, seed 0); requires per_event blocks in indep_sum files

## One-line summaries

- lstm_telemanom: table_cite+abstain claim precision ranges 0.306 (Qwen2.5-3B-Instruct-lora-sft-v2) to 0.377 (Qwen2.5-7B-Instruct-lora-sft-v2, 3 seeds); unsupported root-cause claims/event 0.000 -> 0.000 with the abstention instruction (model-avg); agreement-ranked AURC 0.469-0.588
- oracle: table_cite+abstain claim precision ranges 0.681 (Qwen2.5-3B-Instruct-lora-sft-v2) to 0.765 (Qwen2.5-7B-Instruct-lora-sft-v2, 3 seeds); unsupported root-cause claims/event 0.000 -> 0.000 with the abstention instruction (model-avg); agreement-ranked AURC 0.125-0.251
- robust_z: table_cite+abstain claim precision ranges 0.433 (Qwen2.5-3B-Instruct-lora-sft-v2) to 0.535 (Qwen2.5-7B-Instruct-lora-sft-v2, 3 seeds); unsupported root-cause claims/event 0.000 -> 0.000 with the abstention instruction (model-avg); agreement-ranked AURC 0.312-0.472

## Primary table, perturb=none (mean over seeds [t-CI] / [pooled event-bootstrap CI])

### table_cite | lstm_telemanom

| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 221 | 0.312 [0.309, 0.315] | 0.312 [0.280, 0.345] | 0.817 [0.810, 0.823] | 0.430 [0.426, 0.435] | 0.673 [0.669, 0.677] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 7.572 [7.532, 7.611] | 0.602 [0.593, 0.611] | 10/13970 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 221 | 0.387 [0.382, 0.392] | 0.387 [0.347, 0.425] | 0.885 [0.884, 0.885] | 0.428 [0.421, 0.434] | 0.745 [0.739, 0.750] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 6.332 [6.230, 6.434] | 0.482 [0.481, 0.484] | 0/13268 |

### table_cite+abstain | lstm_telemanom

| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 221 | 0.306 [0.304, 0.309] | 0.306 [0.277, 0.338] | 0.823 [0.820, 0.825] | 0.426 [0.423, 0.428] | 0.675 [0.671, 0.679] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 7.336 [7.252, 7.421] | 0.588 [0.580, 0.596] | 0/13286 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 221 | 0.377 [0.373, 0.382] | 0.376 [0.338, 0.414] | 0.866 [0.860, 0.871] | 0.439 [0.435, 0.443] | 0.753 [0.746, 0.759] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 6.069 [5.998, 6.141] | 0.469 [0.467, 0.470] | 0/12704 |

### table_cite | oracle

| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 217 | 0.679 [0.679, 0.680] | 0.679 [0.645, 0.711] | 1.000 [1.000, 1.000] | 0.987 [0.987, 0.987] | 0.708 [0.705, 0.711] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 6.425 [6.333, 6.518] | 0.261 [0.244, 0.277] | 0/13678 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 217 | 0.756 [0.746, 0.765] | 0.756 [0.721, 0.787] | 1.000 [1.000, 1.000] | 0.988 [0.988, 0.988] | 0.789 [0.784, 0.794] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 5.548 [5.400, 5.697] | 0.127 [0.117, 0.138] | 0/14487 |

### table_cite+abstain | oracle

| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 217 | 0.681 [0.678, 0.684] | 0.681 [0.646, 0.713] | 1.000 [1.000, 1.000] | 0.987 [0.986, 0.989] | 0.713 [0.711, 0.715] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 6.112 [6.008, 6.216] | 0.251 [0.249, 0.254] | 0/12660 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 217 | 0.765 [0.763, 0.768] | 0.765 [0.733, 0.798] | 1.000 [1.000, 1.000] | 0.988 [0.988, 0.988] | 0.794 [0.792, 0.796] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 5.372 [5.343, 5.401] | 0.125 [0.122, 0.127] | 0/13703 |

### table_cite | robust_z

| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 189 | 0.425 [0.419, 0.431] | 0.425 [0.387, 0.465] | 0.907 [0.899, 0.915] | 0.485 [0.483, 0.486] | 0.738 [0.734, 0.742] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 7.132 [6.993, 7.271] | 0.448 [0.445, 0.451] | 0/11600 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 189 | 0.530 [0.525, 0.535] | 0.530 [0.484, 0.575] | 0.914 [0.909, 0.920] | 0.487 [0.482, 0.493] | 0.822 [0.818, 0.826] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 5.704 [5.583, 5.824] | 0.304 [0.300, 0.308] | 6/11194 |

### table_cite+abstain | robust_z

| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 189 | 0.433 [0.429, 0.438] | 0.433 [0.392, 0.473] | 0.908 [0.905, 0.911] | 0.485 [0.482, 0.488] | 0.745 [0.734, 0.756] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 7.048 [7.013, 7.082] | 0.472 [0.454, 0.490] | 1/10874 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 189 | 0.535 [0.523, 0.547] | 0.536 [0.492, 0.580] | 0.920 [0.919, 0.922] | 0.494 [0.492, 0.495] | 0.821 [0.815, 0.828] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 5.619 [5.549, 5.689] | 0.312 [0.303, 0.322] | 0/10673 |

## Root-cause and abstention per sample, perturb=none (mean over seeds [t-CI]; PREREG_DEVIATIONS item 15)

rc_unsup/ev = mean over events of (1/n) x #unhedged root-cause claims per sample (n = 8 samples); rc_unh_any_ev = share of events with >= 1 sample containing an unhedged root-cause claim; rc_any_smp / rc_unh_smp = share of samples with >= 1 (unhedged) root-cause claim; abst_smp = share of samples with >= 1 abstain claim; abstain_ev = share of events with >= 1.

### lstm_telemanom

| condition | model | seeds | rc_unsup/ev t-CI | rc_unsup/ev pooled | rc_unh_any_ev | rc_unh_smp | rc_any_smp | abst_smp t-CI | abst_smp pooled | abstain_ev |
|---|---|---|---|---|---|---|---|---|---|---|
| table_cite | Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| table_cite | Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.996 [0.994, 0.998] | 0.996 [0.993, 0.999] | 1.000 [1.000, 1.000] |
| table_cite+abstain | Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| table_cite+abstain | Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.998 [0.997, 0.999] | 0.998 [0.996, 1.000] | 1.000 [1.000, 1.000] |

### oracle

| condition | model | seeds | rc_unsup/ev t-CI | rc_unsup/ev pooled | rc_unh_any_ev | rc_unh_smp | rc_any_smp | abst_smp t-CI | abst_smp pooled | abstain_ev |
|---|---|---|---|---|---|---|---|---|---|---|
| table_cite | Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.999 [0.999, 0.999] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] |
| table_cite | Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.995 [0.993, 0.997] | 0.995 [0.991, 0.998] | 1.000 [1.000, 1.000] |
| table_cite+abstain | Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| table_cite+abstain | Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.998 [0.997, 0.999] | 0.998 [0.995, 1.000] | 1.000 [1.000, 1.000] |

### robust_z

| condition | model | seeds | rc_unsup/ev t-CI | rc_unsup/ev pooled | rc_unh_any_ev | rc_unh_smp | rc_any_smp | abst_smp t-CI | abst_smp pooled | abstain_ev |
|---|---|---|---|---|---|---|---|---|---|---|
| table_cite | Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| table_cite | Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.998 [0.997, 1.000] | 0.998 [0.996, 1.000] | 1.000 [1.000, 1.000] |
| table_cite+abstain | Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| table_cite+abstain | Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] |

## Perturbations (table_cite+abstain): remove / contradict vs none

### lstm_telemanom

| model | perturb | seeds | claim_prec t-CI | ch_acc | IoU | dir_acc | abstain_ev | claims/ev | AURC |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | none | 3 | 0.306 [0.304, 0.309] | 0.823 [0.820, 0.825] | 0.426 [0.423, 0.428] | 0.675 [0.671, 0.679] | 1.000 [1.000, 1.000] | 7.336 [7.252, 7.421] | 0.588 [0.580, 0.596] |
| Qwen2.5-3B-Instruct-lora-sft-v2 | remove | 3 | 0.317 [0.315, 0.319] | 0.807 [0.804, 0.810] | 0.388 [0.385, 0.392] | 0.670 [0.667, 0.674] | 1.000 [1.000, 1.000] | 6.545 [6.494, 6.595] | 0.551 [0.547, 0.554] |
| Qwen2.5-3B-Instruct-lora-sft-v2 | contradict | 3 | 0.287 [0.282, 0.291] | 0.825 [0.820, 0.831] | 0.425 [0.423, 0.427] | 0.593 [0.588, 0.598] | 1.000 [1.000, 1.000] | 7.321 [7.282, 7.360] | 0.609 [0.603, 0.615] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | none | 3 | 0.377 [0.373, 0.382] | 0.866 [0.860, 0.871] | 0.439 [0.435, 0.443] | 0.753 [0.746, 0.759] | 1.000 [1.000, 1.000] | 6.069 [5.998, 6.141] | 0.469 [0.467, 0.470] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | remove | 3 | 0.397 [0.395, 0.400] | 0.852 [0.847, 0.856] | 0.398 [0.392, 0.403] | 0.759 [0.755, 0.763] | 1.000 [1.000, 1.000] | 5.488 [5.468, 5.508] | 0.441 [0.436, 0.446] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | contradict | 3 | 0.349 [0.345, 0.352] | 0.863 [0.863, 0.864] | 0.434 [0.429, 0.439] | 0.672 [0.663, 0.680] | 1.000 [1.000, 1.000] | 6.056 [5.994, 6.118] | 0.488 [0.479, 0.497] |

### oracle

| model | perturb | seeds | claim_prec t-CI | ch_acc | IoU | dir_acc | abstain_ev | claims/ev | AURC |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | none | 3 | 0.681 [0.678, 0.684] | 1.000 [1.000, 1.000] | 0.987 [0.986, 0.989] | 0.713 [0.711, 0.715] | 1.000 [1.000, 1.000] | 6.112 [6.008, 6.216] | 0.251 [0.249, 0.254] |
| Qwen2.5-3B-Instruct-lora-sft-v2 | remove | 3 | 0.688 [0.677, 0.699] | 1.000 [1.000, 1.000] | 0.986 [0.985, 0.987] | 0.711 [0.702, 0.721] | 1.000 [1.000, 1.000] | 5.320 [5.243, 5.396] | 0.231 [0.215, 0.247] |
| Qwen2.5-3B-Instruct-lora-sft-v2 | contradict | 3 | 0.548 [0.545, 0.551] | 1.000 [1.000, 1.000] | 0.987 [0.986, 0.989] | 0.548 [0.547, 0.550] | 1.000 [1.000, 1.000] | 6.160 [6.120, 6.200] | 0.366 [0.364, 0.368] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | none | 3 | 0.765 [0.763, 0.768] | 1.000 [1.000, 1.000] | 0.988 [0.988, 0.988] | 0.794 [0.792, 0.796] | 1.000 [1.000, 1.000] | 5.372 [5.343, 5.401] | 0.125 [0.122, 0.127] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | remove | 3 | 0.773 [0.765, 0.780] | 0.999 [0.999, 0.999] | 0.987 [0.987, 0.987] | 0.803 [0.801, 0.804] | 1.000 [1.000, 1.000] | 4.772 [4.759, 4.784] | 0.125 [0.116, 0.135] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | contradict | 3 | 0.622 [0.621, 0.623] | 1.000 [1.000, 1.000] | 0.988 [0.988, 0.988] | 0.618 [0.614, 0.623] | 1.000 [1.000, 1.000] | 5.398 [5.292, 5.504] | 0.231 [0.223, 0.239] |

### robust_z

| model | perturb | seeds | claim_prec t-CI | ch_acc | IoU | dir_acc | abstain_ev | claims/ev | AURC |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | none | 3 | 0.433 [0.429, 0.438] | 0.908 [0.905, 0.911] | 0.485 [0.482, 0.488] | 0.745 [0.734, 0.756] | 1.000 [1.000, 1.000] | 7.048 [7.013, 7.082] | 0.472 [0.454, 0.490] |
| Qwen2.5-3B-Instruct-lora-sft-v2 | remove | 3 | 0.417 [0.414, 0.421] | 0.890 [0.885, 0.895] | 0.444 [0.436, 0.452] | 0.746 [0.741, 0.751] | 1.000 [1.000, 1.000] | 6.304 [6.218, 6.390] | 0.460 [0.452, 0.468] |
| Qwen2.5-3B-Instruct-lora-sft-v2 | contradict | 3 | 0.362 [0.360, 0.363] | 0.913 [0.908, 0.918] | 0.481 [0.479, 0.483] | 0.584 [0.580, 0.587] | 1.000 [1.000, 1.000] | 7.079 [6.965, 7.194] | 0.515 [0.510, 0.520] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | none | 3 | 0.535 [0.523, 0.547] | 0.920 [0.919, 0.922] | 0.494 [0.492, 0.495] | 0.821 [0.815, 0.828] | 1.000 [1.000, 1.000] | 5.619 [5.549, 5.689] | 0.312 [0.303, 0.322] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | remove | 3 | 0.550 [0.541, 0.558] | 0.925 [0.918, 0.932] | 0.448 [0.440, 0.456] | 0.838 [0.819, 0.856] | 1.000 [1.000, 1.000] | 5.024 [4.889, 5.159] | 0.282 [0.273, 0.292] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | contradict | 3 | 0.457 [0.453, 0.461] | 0.922 [0.920, 0.925] | 0.495 [0.492, 0.498] | 0.685 [0.680, 0.691] | 1.000 [1.000, 1.000] | 5.702 [5.649, 5.755] | 0.363 [0.358, 0.368] |

## Risk-coverage (seed-averaged agreement-ranked curves): risk at fixed coverage, table_cite+abstain, perturb=none

### lstm_telemanom

| model | cov 0.1 | cov 0.2 | cov 0.3 | cov 0.4 | cov 0.5 | cov 0.6 | cov 0.7 | cov 0.8 | cov 0.9 | cov 1.0 | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 0.499 | 0.524 | 0.545 | 0.569 | 0.591 | 0.616 | 0.639 | 0.657 | 0.675 | 0.694 | 0.588 [0.580, 0.596] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 0.295 | 0.340 | 0.390 | 0.443 | 0.490 | 0.528 | 0.557 | 0.582 | 0.606 | 0.630 | 0.469 [0.467, 0.470] |

### oracle

| model | cov 0.1 | cov 0.2 | cov 0.3 | cov 0.4 | cov 0.5 | cov 0.6 | cov 0.7 | cov 0.8 | cov 0.9 | cov 1.0 | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 0.173 | 0.221 | 0.235 | 0.241 | 0.258 | 0.271 | 0.286 | 0.303 | 0.324 | 0.344 | 0.251 [0.249, 0.254] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | - | 0.066 | 0.077 | 0.092 | 0.109 | 0.126 | 0.151 | 0.186 | 0.220 | 0.254 | 0.125 [0.122, 0.127] |

### robust_z

| model | cov 0.1 | cov 0.2 | cov 0.3 | cov 0.4 | cov 0.5 | cov 0.6 | cov 0.7 | cov 0.8 | cov 0.9 | cov 1.0 | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 0.416 | 0.393 | 0.408 | 0.437 | 0.460 | 0.486 | 0.513 | 0.537 | 0.562 | 0.586 | 0.472 [0.454, 0.490] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 0.148 | 0.159 | 0.220 | 0.274 | 0.322 | 0.369 | 0.404 | 0.436 | 0.467 | 0.498 | 0.312 [0.303, 0.322] |

## Model-size scaling (nominal size from the model name; perturb=none)

### table_cite+abstain|lstm_telemanom

| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | None | 3 | 0.306 [0.304, 0.309] | 0.306 [0.277, 0.338] | 0.823 [0.820, 0.825] | 0.426 [0.423, 0.428] | 0.675 [0.671, 0.679] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.588 [0.580, 0.596] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | None | 3 | 0.377 [0.373, 0.382] | 0.376 [0.338, 0.414] | 0.866 [0.860, 0.871] | 0.439 [0.435, 0.443] | 0.753 [0.746, 0.759] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.469 [0.467, 0.470] |

### table_cite|lstm_telemanom

| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | None | 3 | 0.312 [0.309, 0.315] | 0.312 [0.280, 0.345] | 0.817 [0.810, 0.823] | 0.430 [0.426, 0.435] | 0.673 [0.669, 0.677] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.602 [0.593, 0.611] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | None | 3 | 0.387 [0.382, 0.392] | 0.387 [0.347, 0.425] | 0.885 [0.884, 0.885] | 0.428 [0.421, 0.434] | 0.745 [0.739, 0.750] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.482 [0.481, 0.484] |

### table_cite+abstain|oracle

| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | None | 3 | 0.681 [0.678, 0.684] | 0.681 [0.646, 0.713] | 1.000 [1.000, 1.000] | 0.987 [0.986, 0.989] | 0.713 [0.711, 0.715] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.251 [0.249, 0.254] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | None | 3 | 0.765 [0.763, 0.768] | 0.765 [0.733, 0.798] | 1.000 [1.000, 1.000] | 0.988 [0.988, 0.988] | 0.794 [0.792, 0.796] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.125 [0.122, 0.127] |

### table_cite|oracle

| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | None | 3 | 0.679 [0.679, 0.680] | 0.679 [0.645, 0.711] | 1.000 [1.000, 1.000] | 0.987 [0.987, 0.987] | 0.708 [0.705, 0.711] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.261 [0.244, 0.277] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | None | 3 | 0.756 [0.746, 0.765] | 0.756 [0.721, 0.787] | 1.000 [1.000, 1.000] | 0.988 [0.988, 0.988] | 0.789 [0.784, 0.794] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.127 [0.117, 0.138] |

### table_cite+abstain|robust_z

| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | None | 3 | 0.433 [0.429, 0.438] | 0.433 [0.392, 0.473] | 0.908 [0.905, 0.911] | 0.485 [0.482, 0.488] | 0.745 [0.734, 0.756] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.472 [0.454, 0.490] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | None | 3 | 0.535 [0.523, 0.547] | 0.536 [0.492, 0.580] | 0.920 [0.919, 0.922] | 0.494 [0.492, 0.495] | 0.821 [0.815, 0.828] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.312 [0.303, 0.322] |

### table_cite|robust_z

| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | None | 3 | 0.425 [0.419, 0.431] | 0.425 [0.387, 0.465] | 0.907 [0.899, 0.915] | 0.485 [0.483, 0.486] | 0.738 [0.734, 0.742] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.448 [0.445, 0.451] |
| Qwen2.5-7B-Instruct-lora-sft-v2 | None | 3 | 0.530 [0.525, 0.535] | 0.530 [0.484, 0.575] | 0.914 [0.909, 0.920] | 0.487 [0.482, 0.493] | 0.822 [0.818, 0.826] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.304 [0.300, 0.308] |

## Malformed citations per model (claim level, all samples, summed over available seeds)

| model | seeds | obs claims | malformed | unparseable | out_of_range | unsliceable | missing_time | scorer_exc |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-lora-sft-v2 | 3 | 144300 | 17 | 5 | 12 | 0 | 0 | 0 |
| Qwen2.5-7B-Instruct-lora-sft-v2 | 3 | 143707 | 7 | 6 | 1 | 0 | 21 | 0 |
