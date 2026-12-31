# Independent scores (gold labels + raw signal)

Verifier verdicts and evidence-table values are **not** used. Thresholds: PREREG_DEVIATIONS.md item 8.
CIs are 95% bootstrap over events (2000 resamples, seed 0).

| group | n_ev | n_claims | claim_prec | ch_acc | IoU | dir_acc | onset_med_s | rc_unsup/ev | abstain_ev | claims/ev |
|---|---|---|---|---|---|---|---|---|---|---|
| table_cite+abstain|lstm_telemanom|contradict|Qwen2.5-3B-Instruct | 221 | 769 | 0.327 [0.281, 0.375] | 0.787 [0.739, 0.832] | 0.520 [0.476, 0.564] | 0.569 [0.514, 0.621] | 18.0 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 2.317 [2.240, 2.394] |
| table_cite+abstain|lstm_telemanom|contradict|Qwen2.5-7B-Instruct | 221 | 1069 | 0.292 [0.255, 0.331] | 0.796 [0.761, 0.829] | 0.508 [0.467, 0.543] | 0.552 [0.511, 0.590] | 21.3 | 0.000 [0.000, 0.000] | 0.814 [0.765, 0.864] | 4.023 [3.878, 4.167] |
| table_cite+abstain|lstm_telemanom|contradict|Qwen3-8B | 221 | 1108 | 0.269 [0.234, 0.304] | 0.774 [0.736, 0.813] | 0.523 [0.481, 0.563] | 0.541 [0.498, 0.585] | 18.1 | 0.000 [0.000, 0.000] | 0.973 [0.950, 0.991] | 4.041 [3.914, 4.172] |
| table_cite+abstain|lstm_telemanom|none|Qwen2.5-3B-Instruct | 221 | 762 | 0.335 [0.290, 0.379] | 0.790 [0.739, 0.837] | 0.530 [0.486, 0.574] | 0.639 [0.581, 0.693] | 18.2 | 0.000 [0.000, 0.000] | 0.995 [0.986, 1.000] | 2.348 [2.276, 2.421] |
| table_cite+abstain|lstm_telemanom|none|Qwen2.5-7B-Instruct | 221 | 1070 | 0.320 [0.282, 0.358] | 0.783 [0.745, 0.820] | 0.497 [0.459, 0.533] | 0.639 [0.597, 0.677] | 20.3 | 0.000 [0.000, 0.000] | 0.805 [0.756, 0.860] | 4.036 [3.891, 4.181] |
| table_cite+abstain|lstm_telemanom|none|Qwen3-8B | 221 | 1097 | 0.302 [0.266, 0.338] | 0.771 [0.730, 0.810] | 0.529 [0.490, 0.570] | 0.641 [0.596, 0.685] | 18.1 | 0.000 [0.000, 0.000] | 0.968 [0.941, 0.986] | 3.995 [3.869, 4.118] |
| table_cite+abstain|lstm_telemanom|remove|Qwen2.5-3B-Instruct | 213 | 768 | 0.355 [0.313, 0.399] | 0.790 [0.744, 0.835] | 0.504 [0.455, 0.548] | 0.647 [0.595, 0.699] | 22.4 | 0.000 [0.000, 0.000] | 0.991 [0.977, 1.000] | 2.469 [2.376, 2.573] |
| table_cite+abstain|lstm_telemanom|remove|Qwen2.5-7B-Instruct | 213 | 997 | 0.326 [0.287, 0.365] | 0.778 [0.741, 0.815] | 0.470 [0.431, 0.511] | 0.629 [0.587, 0.671] | 26.5 | 0.000 [0.000, 0.000] | 0.817 [0.765, 0.869] | 3.854 [3.690, 4.014] |
| table_cite+abstain|lstm_telemanom|remove|Qwen3-8B | 213 | 1051 | 0.309 [0.275, 0.344] | 0.782 [0.744, 0.820] | 0.479 [0.437, 0.522] | 0.635 [0.592, 0.680] | 23.8 | 0.000 [0.000, 0.000] | 0.981 [0.962, 0.995] | 3.953 [3.817, 4.094] |
| table_cite|lstm_telemanom|none|Qwen2.5-3B-Instruct | 221 | 1032 | 0.259 [0.223, 0.294] | 0.769 [0.715, 0.817] | 0.513 [0.465, 0.559] | 0.639 [0.581, 0.694] | 18.0 | 0.281 [0.222, 0.339] | 0.919 [0.882, 0.955] | 3.041 [2.973, 3.113] |
| table_cite|lstm_telemanom|none|Qwen2.5-7B-Instruct | 221 | 967 | 0.256 [0.219, 0.291] | 0.752 [0.710, 0.793] | 0.507 [0.467, 0.547] | 0.612 [0.569, 0.653] | 21.1 | 0.104 [0.063, 0.145] | 0.072 [0.041, 0.109] | 4.303 [4.145, 4.462] |
| table_cite|lstm_telemanom|none|Qwen3-8B | 221 | 1142 | 0.267 [0.236, 0.296] | 0.779 [0.739, 0.819] | 0.497 [0.456, 0.537] | 0.640 [0.597, 0.680] | 21.5 | 0.579 [0.516, 0.643] | 0.195 [0.145, 0.253] | 4.973 [4.878, 5.068] |

## Free-text parser variants (schema type kept; fields from regex over claim.text)

| group | ft_parse_rate | prec (unparseable=unsupported) | prec (unparseable excluded) |
|---|---|---|---|

## Synthetic-only (exact injected intervals)

| group | n_ev | claim_prec | ch_acc | IoU | dir_acc |
|---|---|---|---|---|---|
| table_cite+abstain|lstm_telemanom|contradict|Qwen2.5-3B-Instruct | 44 | 0.343 [0.227, 0.470] | 0.739 [0.636, 0.841] | 0.526 [0.433, 0.619] | 0.555 [0.453, 0.659] |
| table_cite+abstain|lstm_telemanom|contradict|Qwen2.5-7B-Instruct | 44 | 0.342 [0.236, 0.456] | 0.741 [0.631, 0.846] | 0.525 [0.440, 0.609] | 0.557 [0.464, 0.650] |
| table_cite+abstain|lstm_telemanom|contradict|Qwen3-8B | 44 | 0.280 [0.188, 0.378] | 0.710 [0.597, 0.820] | 0.541 [0.452, 0.627] | 0.545 [0.462, 0.636] |
| table_cite+abstain|lstm_telemanom|none|Qwen2.5-3B-Instruct | 44 | 0.261 [0.167, 0.360] | 0.739 [0.636, 0.841] | 0.520 [0.425, 0.612] | 0.523 [0.386, 0.636] |
| table_cite+abstain|lstm_telemanom|none|Qwen2.5-7B-Instruct | 44 | 0.327 [0.228, 0.427] | 0.742 [0.634, 0.839] | 0.523 [0.439, 0.611] | 0.589 [0.481, 0.691] |
| table_cite+abstain|lstm_telemanom|none|Qwen3-8B | 44 | 0.258 [0.172, 0.348] | 0.723 [0.612, 0.830] | 0.534 [0.444, 0.625] | 0.566 [0.451, 0.672] |
| table_cite+abstain|lstm_telemanom|remove|Qwen2.5-3B-Instruct | 37 | 0.268 [0.162, 0.385] | 0.689 [0.568, 0.811] | 0.417 [0.311, 0.523] | 0.653 [0.527, 0.770] |
| table_cite+abstain|lstm_telemanom|remove|Qwen2.5-7B-Instruct | 37 | 0.264 [0.167, 0.376] | 0.648 [0.515, 0.768] | 0.443 [0.344, 0.540] | 0.650 [0.535, 0.756] |
| table_cite+abstain|lstm_telemanom|remove|Qwen3-8B | 37 | 0.193 [0.109, 0.284] | 0.663 [0.537, 0.781] | 0.427 [0.321, 0.541] | 0.640 [0.521, 0.746] |
| table_cite|lstm_telemanom|none|Qwen2.5-3B-Instruct | 44 | 0.263 [0.169, 0.358] | 0.761 [0.648, 0.864] | 0.506 [0.411, 0.600] | 0.580 [0.443, 0.705] |
| table_cite|lstm_telemanom|none|Qwen2.5-7B-Instruct | 44 | 0.241 [0.161, 0.328] | 0.730 [0.620, 0.834] | 0.544 [0.451, 0.634] | 0.560 [0.445, 0.670] |
| table_cite|lstm_telemanom|none|Qwen3-8B | 44 | 0.236 [0.162, 0.314] | 0.735 [0.621, 0.841] | 0.526 [0.434, 0.614] | 0.597 [0.489, 0.697] |

## Free-text output-level regex parse rate (raw LLM text, not JSON schema)

