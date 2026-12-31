# Item 4 LoRA SFT vs prompting-only (20261116_082056_lora_v2 vs 20261115_055836_scale)

LoRA trained on TRAIN-split programmatic targets (PREREG_DEVIATIONS item 12); evaluated on the same DEV prompts as the scale run (table_cite +/- abstain, three detectors, REMOVE/CONTRADICT), n=8 T=0.7, seeds 0-2, independent scorer.
CIs: t = 95% t-interval over per-seed means; paired = 95% event-bootstrap of the seed-averaged per-event difference (LoRA - base) on common events (2000 resamples, seed 0).

## Qwen2.5-7B-Instruct-lora-sft-v2 vs Qwen2.5-7B-Instruct

- Eval files: eval files PRESENT, status=ok: seeds [0, 1, 2], n_samples=59328, parseable samples=59328, n_claims=231146, degenerate (single repeated unit) samples=0 (0.0%).
- Training: training finite: 54 logged steps, val_loss [0.01879983233547151, 0.01706146183234635].

Training: {"n_train_examples": 4989, "steps": 535, "val_loss_history": [{"epoch": 0, "step": 267, "val_loss": 0.01879983233547151}, {"epoch": 1, "step": 535, "val_loss": 0.01706146183234635}], "train_wall_h": 0.8184209711684121, "trainable_params": 40370176}

| condition | seeds L/B | metric | LoRA t-CI | base t-CI | diff (L-B) t-CI over seeds | paired event-boot diff |
|---|---|---|---|---|---|---|
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | claim_prec | 0.349 [0.345, 0.352] | 0.254 [0.244, 0.264] | 0.095 [0.086, 0.104] | 0.094 [0.070, 0.119] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | ch_acc | 0.863 [0.863, 0.864] | 0.765 [0.762, 0.767] | 0.099 [0.097, 0.101] | 0.099 [0.075, 0.125] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | IoU | 0.434 [0.429, 0.439] | 0.465 [0.461, 0.468] | -0.031 [-0.033, -0.028] | -0.035 [-0.053, -0.017] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | dir_acc | 0.672 [0.663, 0.680] | 0.549 [0.544, 0.555] | 0.123 [0.118, 0.127] | 0.124 [0.096, 0.151] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | claims/ev | 6.056 [5.994, 6.118] | 8.780 [8.605, 8.954] | -2.724 [-2.949, -2.499] | -2.724 [-3.110, -2.332] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.057 [0.050, 0.065] | -0.057 [-0.065, -0.050] | -0.057 [-0.067, -0.047] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | abst_smp | 0.998 [0.997, 0.999] | 0.816 [0.807, 0.824] | 0.182 [0.173, 0.192] | 0.182 [0.163, 0.203] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | aurc | 0.488 [0.479, 0.497] | 0.719 [0.713, 0.724] | -0.231 [-0.238, -0.224] | - |
| table_cite+abstain|lstm_telemanom|none | 3/3 | claim_prec | 0.377 [0.373, 0.382] | 0.268 [0.264, 0.273] | 0.109 [0.107, 0.111] | 0.108 [0.086, 0.131] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | ch_acc | 0.866 [0.860, 0.871] | 0.768 [0.767, 0.770] | 0.097 [0.091, 0.103] | 0.098 [0.075, 0.121] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | IoU | 0.439 [0.435, 0.443] | 0.459 [0.455, 0.462] | -0.020 [-0.026, -0.013] | -0.028 [-0.046, -0.010] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | dir_acc | 0.753 [0.746, 0.759] | 0.627 [0.617, 0.636] | 0.126 [0.112, 0.140] | 0.127 [0.102, 0.151] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | claims/ev | 6.069 [5.998, 6.141] | 8.380 [8.302, 8.458] | -2.311 [-2.386, -2.236] | -2.311 [-2.686, -1.953] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.054 [0.050, 0.057] | -0.054 [-0.057, -0.050] | -0.054 [-0.064, -0.043] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | abst_smp | 0.998 [0.997, 0.999] | 0.808 [0.797, 0.819] | 0.190 [0.180, 0.201] | 0.190 [0.168, 0.213] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | aurc | 0.469 [0.467, 0.470] | 0.697 [0.692, 0.701] | -0.228 [-0.231, -0.225] | - |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | claim_prec | 0.397 [0.395, 0.400] | 0.263 [0.262, 0.264] | 0.134 [0.131, 0.138] | 0.134 [0.104, 0.165] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | ch_acc | 0.852 [0.847, 0.856] | 0.760 [0.756, 0.764] | 0.092 [0.090, 0.093] | 0.092 [0.071, 0.114] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | IoU | 0.398 [0.392, 0.403] | 0.399 [0.396, 0.402] | -0.001 [-0.009, 0.006] | -0.005 [-0.020, 0.011] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | dir_acc | 0.759 [0.755, 0.763] | 0.624 [0.617, 0.630] | 0.135 [0.128, 0.143] | 0.135 [0.109, 0.161] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | claims/ev | 5.488 [5.468, 5.508] | 8.038 [7.911, 8.164] | -2.549 [-2.656, -2.442] | -2.549 [-2.937, -2.178] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.064 [0.050, 0.079] | -0.064 [-0.079, -0.050] | -0.064 [-0.078, -0.052] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | abst_smp | 0.998 [0.997, 0.999] | 0.818 [0.811, 0.825] | 0.180 [0.173, 0.187] | 0.180 [0.159, 0.201] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | aurc | 0.441 [0.436, 0.446] | 0.666 [0.663, 0.668] | -0.224 [-0.232, -0.217] | - |
| table_cite+abstain|oracle|contradict | 3/3 | claim_prec | 0.622 [0.621, 0.623] | 0.483 [0.480, 0.486] | 0.139 [0.136, 0.142] | 0.139 [0.112, 0.165] |
| table_cite+abstain|oracle|contradict | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.961 [0.957, 0.966] | 0.039 [0.034, 0.043] | 0.039 [0.029, 0.049] |
| table_cite+abstain|oracle|contradict | 3/3 | IoU | 0.988 [0.988, 0.988] | 0.963 [0.963, 0.964] | 0.025 [0.024, 0.026] | 0.025 [0.016, 0.035] |
| table_cite+abstain|oracle|contradict | 3/3 | dir_acc | 0.618 [0.614, 0.623] | 0.539 [0.534, 0.543] | 0.080 [0.072, 0.087] | 0.080 [0.053, 0.105] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|contradict | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 0.997 [0.990, 1.004] | 0.003 [-0.004, 0.010] | 0.003 [0.000, 0.009] |
| table_cite+abstain|oracle|contradict | 3/3 | claims/ev | 5.398 [5.292, 5.504] | 9.364 [9.255, 9.473] | -3.966 [-4.079, -3.854] | -3.966 [-4.363, -3.558] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.045 [0.040, 0.050] | -0.045 [-0.050, -0.040] | -0.045 [-0.055, -0.035] |
| table_cite+abstain|oracle|contradict | 3/3 | abst_smp | 0.998 [0.996, 1.000] | 0.702 [0.698, 0.706] | 0.296 [0.292, 0.300] | 0.296 [0.266, 0.327] |
| table_cite+abstain|oracle|contradict | 3/3 | aurc | 0.231 [0.223, 0.239] | 0.467 [0.459, 0.475] | -0.236 [-0.251, -0.220] | - |
| table_cite+abstain|oracle|none | 3/3 | claim_prec | 0.765 [0.763, 0.768] | 0.577 [0.567, 0.586] | 0.189 [0.181, 0.196] | 0.189 [0.163, 0.215] |
| table_cite+abstain|oracle|none | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.960 [0.951, 0.969] | 0.040 [0.031, 0.049] | 0.040 [0.030, 0.050] |
| table_cite+abstain|oracle|none | 3/3 | IoU | 0.988 [0.988, 0.988] | 0.966 [0.964, 0.968] | 0.022 [0.020, 0.024] | 0.022 [0.013, 0.032] |
| table_cite+abstain|oracle|none | 3/3 | dir_acc | 0.794 [0.792, 0.796] | 0.683 [0.675, 0.692] | 0.111 [0.100, 0.121] | 0.111 [0.087, 0.136] |
| table_cite+abstain|oracle|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 0.995 [0.995, 0.995] | 0.005 [0.005, 0.005] | 0.005 [0.000, 0.014] |
| table_cite+abstain|oracle|none | 3/3 | claims/ev | 5.372 [5.343, 5.401] | 9.077 [9.037, 9.117] | -3.705 [-3.774, -3.636] | -3.705 [-4.084, -3.323] |
| table_cite+abstain|oracle|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.044 [0.041, 0.047] | -0.044 [-0.047, -0.041] | -0.044 [-0.055, -0.033] |
| table_cite+abstain|oracle|none | 3/3 | abst_smp | 0.998 [0.997, 0.999] | 0.704 [0.690, 0.717] | 0.294 [0.282, 0.307] | 0.294 [0.262, 0.327] |
| table_cite+abstain|oracle|none | 3/3 | aurc | 0.125 [0.122, 0.127] | 0.334 [0.331, 0.336] | -0.209 [-0.213, -0.205] | - |
| table_cite+abstain|oracle|remove | 3/3 | claim_prec | 0.773 [0.765, 0.780] | 0.565 [0.555, 0.574] | 0.208 [0.192, 0.224] | 0.208 [0.178, 0.238] |
| table_cite+abstain|oracle|remove | 3/3 | ch_acc | 0.999 [0.999, 0.999] | 0.945 [0.941, 0.949] | 0.054 [0.050, 0.058] | 0.054 [0.042, 0.069] |
| table_cite+abstain|oracle|remove | 3/3 | IoU | 0.987 [0.987, 0.987] | 0.944 [0.939, 0.949] | 0.043 [0.038, 0.048] | 0.043 [0.031, 0.058] |
| table_cite+abstain|oracle|remove | 3/3 | dir_acc | 0.803 [0.801, 0.804] | 0.650 [0.644, 0.656] | 0.153 [0.146, 0.160] | 0.153 [0.125, 0.180] |
| table_cite+abstain|oracle|remove | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|remove | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|remove | 3/3 | claims/ev | 4.772 [4.759, 4.784] | 8.523 [8.472, 8.573] | -3.751 [-3.814, -3.688] | -3.751 [-4.166, -3.359] |
| table_cite+abstain|oracle|remove | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|remove | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|remove | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.042 [0.034, 0.051] | -0.042 [-0.051, -0.034] | -0.042 [-0.052, -0.033] |
| table_cite+abstain|oracle|remove | 3/3 | abst_smp | 0.999 [0.998, 1.000] | 0.736 [0.734, 0.737] | 0.263 [0.261, 0.266] | 0.263 [0.237, 0.290] |
| table_cite+abstain|oracle|remove | 3/3 | aurc | 0.125 [0.116, 0.135] | 0.338 [0.331, 0.345] | -0.213 [-0.228, -0.197] | - |
| table_cite+abstain|robust_z|contradict | 3/3 | claim_prec | 0.457 [0.453, 0.461] | 0.333 [0.331, 0.334] | 0.124 [0.121, 0.126] | 0.121 [0.091, 0.153] |
| table_cite+abstain|robust_z|contradict | 3/3 | ch_acc | 0.922 [0.920, 0.925] | 0.860 [0.852, 0.868] | 0.062 [0.056, 0.068] | 0.062 [0.045, 0.080] |
| table_cite+abstain|robust_z|contradict | 3/3 | IoU | 0.495 [0.492, 0.498] | 0.526 [0.522, 0.530] | -0.031 [-0.036, -0.027] | -0.034 [-0.054, -0.014] |
| table_cite+abstain|robust_z|contradict | 3/3 | dir_acc | 0.685 [0.680, 0.691] | 0.568 [0.564, 0.571] | 0.118 [0.114, 0.122] | 0.114 [0.081, 0.147] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|contradict | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|contradict | 3/3 | claims/ev | 5.702 [5.649, 5.755] | 9.695 [9.486, 9.904] | -3.993 [-4.149, -3.837] | -3.993 [-4.504, -3.487] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.048 [0.035, 0.062] | -0.048 [-0.062, -0.035] | -0.048 [-0.060, -0.038] |
| table_cite+abstain|robust_z|contradict | 3/3 | abst_smp | 0.999 [0.999, 0.999] | 0.809 [0.801, 0.816] | 0.191 [0.183, 0.198] | 0.191 [0.168, 0.214] |
| table_cite+abstain|robust_z|contradict | 3/3 | aurc | 0.363 [0.358, 0.368] | 0.602 [0.592, 0.613] | -0.239 [-0.254, -0.224] | - |
| table_cite+abstain|robust_z|none | 3/3 | claim_prec | 0.535 [0.523, 0.547] | 0.407 [0.404, 0.410] | 0.128 [0.113, 0.143] | 0.129 [0.097, 0.161] |
| table_cite+abstain|robust_z|none | 3/3 | ch_acc | 0.920 [0.919, 0.922] | 0.871 [0.870, 0.873] | 0.049 [0.047, 0.052] | 0.049 [0.031, 0.067] |
| table_cite+abstain|robust_z|none | 3/3 | IoU | 0.494 [0.492, 0.495] | 0.524 [0.521, 0.528] | -0.031 [-0.036, -0.026] | -0.035 [-0.052, -0.018] |
| table_cite+abstain|robust_z|none | 3/3 | dir_acc | 0.821 [0.815, 0.828] | 0.715 [0.708, 0.722] | 0.107 [0.093, 0.120] | 0.108 [0.077, 0.138] |
| table_cite+abstain|robust_z|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|none | 3/3 | claims/ev | 5.619 [5.549, 5.689] | 9.845 [9.708, 9.982] | -4.226 [-4.423, -4.028] | -4.226 [-4.760, -3.688] |
| table_cite+abstain|robust_z|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.049 [0.040, 0.057] | -0.049 [-0.057, -0.040] | -0.049 [-0.060, -0.039] |
| table_cite+abstain|robust_z|none | 3/3 | abst_smp | 0.999 [0.998, 1.000] | 0.816 [0.810, 0.822] | 0.183 [0.177, 0.189] | 0.183 [0.162, 0.205] |
| table_cite+abstain|robust_z|none | 3/3 | aurc | 0.312 [0.303, 0.322] | 0.514 [0.509, 0.519] | -0.202 [-0.210, -0.193] | - |
| table_cite+abstain|robust_z|remove | 3/3 | claim_prec | 0.550 [0.541, 0.558] | 0.394 [0.384, 0.403] | 0.156 [0.154, 0.158] | 0.153 [0.120, 0.192] |
| table_cite+abstain|robust_z|remove | 3/3 | ch_acc | 0.925 [0.918, 0.932] | 0.847 [0.844, 0.849] | 0.078 [0.072, 0.085] | 0.071 [0.049, 0.095] |
| table_cite+abstain|robust_z|remove | 3/3 | IoU | 0.448 [0.440, 0.456] | 0.474 [0.469, 0.479] | -0.026 [-0.029, -0.023] | -0.024 [-0.041, -0.007] |
| table_cite+abstain|robust_z|remove | 3/3 | dir_acc | 0.838 [0.819, 0.856] | 0.715 [0.712, 0.718] | 0.123 [0.106, 0.140] | 0.124 [0.094, 0.157] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|remove | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|remove | 3/3 | claims/ev | 5.024 [4.889, 5.159] | 8.845 [8.714, 8.976] | -3.821 [-3.902, -3.741] | -3.821 [-4.276, -3.361] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.062 [0.054, 0.070] | -0.062 [-0.070, -0.054] | -0.062 [-0.075, -0.050] |
| table_cite+abstain|robust_z|remove | 3/3 | abst_smp | 1.000 [0.999, 1.001] | 0.801 [0.780, 0.822] | 0.198 [0.177, 0.220] | 0.198 [0.175, 0.225] |
| table_cite+abstain|robust_z|remove | 3/3 | aurc | 0.282 [0.273, 0.292] | 0.532 [0.524, 0.540] | -0.249 [-0.257, -0.241] | - |
| table_cite|lstm_telemanom|none | 3/3 | claim_prec | 0.387 [0.382, 0.392] | 0.220 [0.216, 0.223] | 0.168 [0.162, 0.174] | 0.163 [0.135, 0.189] |
| table_cite|lstm_telemanom|none | 3/3 | ch_acc | 0.885 [0.884, 0.885] | 0.754 [0.750, 0.758] | 0.131 [0.126, 0.135] | 0.113 [0.091, 0.135] |
| table_cite|lstm_telemanom|none | 3/3 | IoU | 0.428 [0.421, 0.434] | 0.452 [0.447, 0.457] | -0.025 [-0.034, -0.015] | -0.028 [-0.046, -0.009] |
| table_cite|lstm_telemanom|none | 3/3 | dir_acc | 0.745 [0.739, 0.750] | 0.597 [0.589, 0.606] | 0.147 [0.134, 0.161] | 0.157 [0.130, 0.185] |
| table_cite|lstm_telemanom|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.195 [0.187, 0.203] | -0.195 [-0.203, -0.187] | -0.195 [-0.216, -0.175] |
| table_cite|lstm_telemanom|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 0.653 [0.625, 0.681] | 0.347 [0.319, 0.375] | 0.347 [0.290, 0.407] |
| table_cite|lstm_telemanom|none | 3/3 | claims/ev | 6.332 [6.230, 6.434] | 10.285 [10.206, 10.364] | -3.953 [-4.131, -3.775] | -3.953 [-4.413, -3.516] |
| table_cite|lstm_telemanom|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.768 [0.755, 0.781] | -0.768 [-0.781, -0.755] | -0.768 [-0.819, -0.713] |
| table_cite|lstm_telemanom|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.195 [0.187, 0.203] | -0.195 [-0.203, -0.187] | -0.195 [-0.216, -0.175] |
| table_cite|lstm_telemanom|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.562 [0.560, 0.565] | -0.562 [-0.565, -0.560] | -0.562 [-0.588, -0.536] |
| table_cite|lstm_telemanom|none | 3/3 | abst_smp | 0.996 [0.994, 0.998] | 0.137 [0.122, 0.153] | 0.859 [0.845, 0.872] | 0.859 [0.841, 0.876] |
| table_cite|lstm_telemanom|none | 3/3 | aurc | 0.482 [0.481, 0.484] | 0.733 [0.731, 0.734] | -0.250 [-0.251, -0.250] | - |
| table_cite|oracle|none | 3/3 | claim_prec | 0.756 [0.746, 0.765] | 0.493 [0.486, 0.501] | 0.262 [0.248, 0.276] | 0.260 [0.233, 0.288] |
| table_cite|oracle|none | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.906 [0.902, 0.911] | 0.094 [0.089, 0.098] | 0.094 [0.079, 0.109] |
| table_cite|oracle|none | 3/3 | IoU | 0.988 [0.988, 0.988] | 0.943 [0.935, 0.950] | 0.045 [0.037, 0.053] | 0.045 [0.034, 0.058] |
| table_cite|oracle|none | 3/3 | dir_acc | 0.789 [0.784, 0.794] | 0.645 [0.639, 0.650] | 0.144 [0.134, 0.155] | 0.141 [0.112, 0.168] |
| table_cite|oracle|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.192 [0.181, 0.203] | -0.192 [-0.203, -0.181] | -0.192 [-0.212, -0.173] |
| table_cite|oracle|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 0.599 [0.549, 0.649] | 0.401 [0.351, 0.451] | 0.401 [0.341, 0.462] |
| table_cite|oracle|none | 3/3 | claims/ev | 5.548 [5.400, 5.697] | 10.538 [10.431, 10.644] | -4.989 [-5.202, -4.777] | -4.989 [-5.433, -4.562] |
| table_cite|oracle|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.768 [0.744, 0.792] | -0.768 [-0.792, -0.744] | -0.768 [-0.820, -0.717] |
| table_cite|oracle|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.192 [0.181, 0.203] | -0.192 [-0.203, -0.181] | -0.192 [-0.212, -0.173] |
| table_cite|oracle|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.508 [0.486, 0.531] | -0.508 [-0.531, -0.486] | -0.508 [-0.536, -0.480] |
| table_cite|oracle|none | 3/3 | abst_smp | 0.995 [0.993, 0.997] | 0.140 [0.131, 0.150] | 0.855 [0.844, 0.866] | 0.855 [0.833, 0.875] |
| table_cite|oracle|none | 3/3 | aurc | 0.127 [0.117, 0.138] | 0.377 [0.361, 0.393] | -0.249 [-0.276, -0.223] | - |
| table_cite|robust_z|none | 3/3 | claim_prec | 0.530 [0.525, 0.535] | 0.339 [0.332, 0.345] | 0.192 [0.182, 0.201] | 0.192 [0.158, 0.224] |
| table_cite|robust_z|none | 3/3 | ch_acc | 0.914 [0.909, 0.920] | 0.844 [0.840, 0.847] | 0.071 [0.065, 0.076] | 0.071 [0.052, 0.089] |
| table_cite|robust_z|none | 3/3 | IoU | 0.487 [0.482, 0.493] | 0.513 [0.507, 0.520] | -0.026 [-0.037, -0.015] | -0.026 [-0.048, -0.004] |
| table_cite|robust_z|none | 3/3 | dir_acc | 0.822 [0.818, 0.826] | 0.686 [0.685, 0.688] | 0.136 [0.130, 0.141] | 0.136 [0.104, 0.168] |
| table_cite|robust_z|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.194 [0.184, 0.203] | -0.194 [-0.203, -0.184] | -0.194 [-0.215, -0.173] |
| table_cite|robust_z|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 0.637 [0.629, 0.644] | 0.363 [0.356, 0.371] | 0.363 [0.298, 0.425] |
| table_cite|robust_z|none | 3/3 | claims/ev | 5.704 [5.583, 5.824] | 11.554 [11.508, 11.600] | -5.850 [-5.960, -5.740] | -5.850 [-6.399, -5.300] |
| table_cite|robust_z|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.804 [0.747, 0.862] | -0.804 [-0.862, -0.747] | -0.804 [-0.855, -0.753] |
| table_cite|robust_z|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.194 [0.184, 0.203] | -0.194 [-0.203, -0.184] | -0.194 [-0.215, -0.173] |
| table_cite|robust_z|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.523 [0.520, 0.526] | -0.523 [-0.526, -0.520] | -0.523 [-0.550, -0.497] |
| table_cite|robust_z|none | 3/3 | abst_smp | 0.998 [0.997, 1.000] | 0.152 [0.148, 0.155] | 0.847 [0.844, 0.849] | 0.847 [0.821, 0.869] |
| table_cite|robust_z|none | 3/3 | aurc | 0.304 [0.300, 0.308] | 0.550 [0.543, 0.558] | -0.246 [-0.256, -0.236] | - |

### Headline (table_cite+abstain, perturb=none)

| detector | claim_prec LoRA | claim_prec base | paired diff | rc_unsup/ev LoRA | base | abstain_ev LoRA | base | IoU LoRA | base |
|---|---|---|---|---|---|---|---|---|---|
| oracle | 0.765 [0.763, 0.768] | 0.577 [0.567, 0.586] | 0.189 [0.163, 0.215] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.995 [0.995, 0.995] | 0.988 [0.988, 0.988] | 0.966 [0.964, 0.968] |
| robust_z | 0.535 [0.523, 0.547] | 0.407 [0.404, 0.410] | 0.129 [0.097, 0.161] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.494 [0.492, 0.495] | 0.524 [0.521, 0.528] |
| lstm_telemanom | 0.377 [0.373, 0.382] | 0.268 [0.264, 0.273] | 0.108 [0.086, 0.131] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.439 [0.435, 0.443] | 0.459 [0.455, 0.462] |

## Qwen2.5-3B-Instruct-lora-sft-v2 vs Qwen2.5-3B-Instruct

- Eval files: eval files PRESENT, status=ok: seeds [0, 1, 2], n_samples=59328, parseable samples=59328, n_claims=231392, degenerate (single repeated unit) samples=0 (0.0%).
- Training: training finite: 54 logged steps, val_loss [0.019704013512657752, 0.01900912243264462].

Training: {"n_train_examples": 4989, "steps": 535, "val_loss_history": [{"epoch": 0, "step": 267, "val_loss": 0.019704013512657752}, {"epoch": 1, "step": 535, "val_loss": 0.01900912243264462}], "train_wall_h": 0.5395024212201437, "trainable_params": 29933568}

| condition | seeds L/B | metric | LoRA t-CI | base t-CI | diff (L-B) t-CI over seeds | paired event-boot diff |
|---|---|---|---|---|---|---|
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | claim_prec | 0.287 [0.282, 0.291] | 0.210 [0.205, 0.216] | 0.077 [0.073, 0.080] | 0.077 [0.057, 0.098] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | ch_acc | 0.825 [0.820, 0.831] | 0.771 [0.759, 0.784] | 0.054 [0.036, 0.072] | 0.054 [0.033, 0.076] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | IoU | 0.425 [0.423, 0.427] | 0.482 [0.471, 0.494] | -0.057 [-0.070, -0.045] | -0.055 [-0.073, -0.037] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | dir_acc | 0.593 [0.588, 0.598] | 0.561 [0.557, 0.565] | 0.032 [0.031, 0.033] | 0.032 [0.010, 0.057] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.005 [0.003, 0.007] | -0.005 [-0.007, -0.003] | -0.005 [-0.008, -0.002] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | claims/ev | 7.321 [7.282, 7.360] | 8.226 [8.126, 8.326] | -0.905 [-1.043, -0.767] | -0.905 [-1.240, -0.558] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.039 [0.022, 0.056] | -0.039 [-0.056, -0.022] | -0.039 [-0.063, -0.017] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.005 [0.003, 0.007] | -0.005 [-0.007, -0.003] | -0.005 [-0.008, -0.002] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.033 [0.028, 0.038] | -0.033 [-0.038, -0.028] | -0.033 [-0.041, -0.025] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.969 [0.964, 0.973] | 0.031 [0.027, 0.036] | 0.031 [0.024, 0.039] |
| table_cite+abstain|lstm_telemanom|contradict | 3/3 | aurc | 0.609 [0.603, 0.615] | 0.720 [0.714, 0.726] | -0.111 [-0.114, -0.107] | - |
| table_cite+abstain|lstm_telemanom|none | 3/3 | claim_prec | 0.306 [0.304, 0.309] | 0.222 [0.219, 0.225] | 0.084 [0.082, 0.087] | 0.084 [0.064, 0.106] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | ch_acc | 0.823 [0.820, 0.825] | 0.771 [0.765, 0.776] | 0.052 [0.048, 0.056] | 0.052 [0.031, 0.073] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | IoU | 0.426 [0.423, 0.428] | 0.482 [0.474, 0.490] | -0.056 [-0.064, -0.048] | -0.056 [-0.073, -0.039] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | dir_acc | 0.675 [0.671, 0.679] | 0.628 [0.619, 0.636] | 0.048 [0.036, 0.059] | 0.048 [0.026, 0.070] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.005 [0.005, 0.006] | -0.005 [-0.006, -0.005] | -0.005 [-0.009, -0.002] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | claims/ev | 7.336 [7.252, 7.421] | 8.418 [8.220, 8.616] | -1.081 [-1.364, -0.799] | -1.081 [-1.427, -0.745] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.044 [0.037, 0.050] | -0.044 [-0.050, -0.037] | -0.044 [-0.071, -0.020] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.005 [0.005, 0.006] | -0.005 [-0.006, -0.005] | -0.005 [-0.009, -0.002] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.033 [0.029, 0.037] | -0.033 [-0.037, -0.029] | -0.033 [-0.041, -0.025] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.969 [0.966, 0.971] | 0.031 [0.029, 0.034] | 0.031 [0.024, 0.038] |
| table_cite+abstain|lstm_telemanom|none | 3/3 | aurc | 0.588 [0.580, 0.596] | 0.703 [0.695, 0.711] | -0.115 [-0.130, -0.101] | - |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | claim_prec | 0.317 [0.315, 0.319] | 0.230 [0.225, 0.234] | 0.087 [0.085, 0.090] | 0.087 [0.066, 0.111] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | ch_acc | 0.807 [0.804, 0.810] | 0.777 [0.775, 0.779] | 0.029 [0.027, 0.032] | 0.029 [0.006, 0.052] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | IoU | 0.388 [0.385, 0.392] | 0.430 [0.421, 0.438] | -0.041 [-0.053, -0.030] | -0.047 [-0.065, -0.030] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | dir_acc | 0.670 [0.667, 0.674] | 0.591 [0.577, 0.604] | 0.080 [0.070, 0.090] | 0.080 [0.052, 0.108] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.002 [0.002, 0.002] | -0.002 [-0.002, -0.002] | -0.002 [-0.005, -0.001] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | claims/ev | 6.545 [6.494, 6.595] | 8.282 [8.080, 8.484] | -1.737 [-1.990, -1.485] | -1.737 [-2.202, -1.290] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.019 [0.019, 0.019] | -0.019 [-0.019, -0.019] | -0.019 [-0.038, -0.005] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.002 [0.002, 0.002] | -0.002 [-0.002, -0.002] | -0.002 [-0.005, -0.001] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.024 [0.021, 0.026] | -0.024 [-0.026, -0.021] | -0.024 [-0.031, -0.017] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | abst_smp | 1.000 [0.999, 1.001] | 0.975 [0.970, 0.980] | 0.025 [0.019, 0.030] | 0.025 [0.018, 0.032] |
| table_cite+abstain|lstm_telemanom|remove | 3/3 | aurc | 0.551 [0.547, 0.554] | 0.683 [0.679, 0.687] | -0.132 [-0.137, -0.127] | - |
| table_cite+abstain|oracle|contradict | 3/3 | claim_prec | 0.548 [0.545, 0.551] | 0.372 [0.359, 0.385] | 0.176 [0.166, 0.186] | 0.176 [0.151, 0.203] |
| table_cite+abstain|oracle|contradict | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.950 [0.937, 0.963] | 0.050 [0.037, 0.063] | 0.050 [0.032, 0.071] |
| table_cite+abstain|oracle|contradict | 3/3 | IoU | 0.987 [0.986, 0.989] | 0.970 [0.963, 0.976] | 0.018 [0.012, 0.023] | 0.018 [0.010, 0.027] |
| table_cite+abstain|oracle|contradict | 3/3 | dir_acc | 0.548 [0.547, 0.550] | 0.525 [0.524, 0.526] | 0.023 [0.021, 0.025] | 0.023 [0.002, 0.045] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.007 [0.005, 0.009] | -0.007 [-0.009, -0.005] | -0.007 [-0.011, -0.004] |
| table_cite+abstain|oracle|contradict | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|contradict | 3/3 | claims/ev | 6.160 [6.120, 6.200] | 8.515 [8.303, 8.726] | -2.355 [-2.604, -2.105] | -2.355 [-2.682, -2.015] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.057 [0.044, 0.070] | -0.057 [-0.070, -0.044] | -0.057 [-0.086, -0.032] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.007 [0.005, 0.009] | -0.007 [-0.009, -0.005] | -0.007 [-0.011, -0.004] |
| table_cite+abstain|oracle|contradict | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.035 [0.028, 0.041] | -0.035 [-0.041, -0.028] | -0.035 [-0.043, -0.027] |
| table_cite+abstain|oracle|contradict | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.955 [0.946, 0.964] | 0.045 [0.036, 0.054] | 0.045 [0.036, 0.055] |
| table_cite+abstain|oracle|contradict | 3/3 | aurc | 0.366 [0.364, 0.368] | 0.532 [0.523, 0.542] | -0.166 [-0.177, -0.155] | - |
| table_cite+abstain|oracle|none | 3/3 | claim_prec | 0.681 [0.678, 0.684] | 0.450 [0.438, 0.462] | 0.231 [0.221, 0.241] | 0.231 [0.201, 0.260] |
| table_cite+abstain|oracle|none | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.953 [0.952, 0.954] | 0.047 [0.046, 0.048] | 0.047 [0.030, 0.065] |
| table_cite+abstain|oracle|none | 3/3 | IoU | 0.987 [0.986, 0.989] | 0.968 [0.958, 0.977] | 0.020 [0.012, 0.028] | 0.020 [0.012, 0.029] |
| table_cite+abstain|oracle|none | 3/3 | dir_acc | 0.713 [0.711, 0.715] | 0.679 [0.675, 0.683] | 0.034 [0.032, 0.037] | 0.034 [0.013, 0.056] |
| table_cite+abstain|oracle|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.004 [0.001, 0.008] | -0.004 [-0.008, -0.001] | -0.004 [-0.007, -0.002] |
| table_cite+abstain|oracle|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|none | 3/3 | claims/ev | 6.112 [6.008, 6.216] | 8.467 [8.327, 8.607] | -2.355 [-2.598, -2.111] | -2.355 [-2.685, -2.041] |
| table_cite+abstain|oracle|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.035 [0.007, 0.064] | -0.035 [-0.064, -0.007] | -0.035 [-0.058, -0.017] |
| table_cite+abstain|oracle|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.004 [0.001, 0.008] | -0.004 [-0.008, -0.001] | -0.004 [-0.007, -0.002] |
| table_cite+abstain|oracle|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.031 [0.027, 0.035] | -0.031 [-0.035, -0.027] | -0.031 [-0.039, -0.024] |
| table_cite+abstain|oracle|none | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.946 [0.941, 0.952] | 0.054 [0.048, 0.059] | 0.054 [0.043, 0.066] |
| table_cite+abstain|oracle|none | 3/3 | aurc | 0.251 [0.249, 0.254] | 0.396 [0.393, 0.400] | -0.145 [-0.150, -0.140] | - |
| table_cite+abstain|oracle|remove | 3/3 | claim_prec | 0.688 [0.677, 0.699] | 0.446 [0.432, 0.460] | 0.242 [0.233, 0.251] | 0.242 [0.216, 0.269] |
| table_cite+abstain|oracle|remove | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.957 [0.941, 0.973] | 0.043 [0.027, 0.059] | 0.043 [0.027, 0.061] |
| table_cite+abstain|oracle|remove | 3/3 | IoU | 0.986 [0.985, 0.987] | 0.953 [0.950, 0.956] | 0.033 [0.029, 0.037] | 0.033 [0.021, 0.047] |
| table_cite+abstain|oracle|remove | 3/3 | dir_acc | 0.711 [0.702, 0.721] | 0.658 [0.640, 0.675] | 0.054 [0.046, 0.062] | 0.054 [0.033, 0.074] |
| table_cite+abstain|oracle|remove | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.003 [0.002, 0.004] | -0.003 [-0.004, -0.002] | -0.003 [-0.006, -0.001] |
| table_cite+abstain|oracle|remove | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|oracle|remove | 3/3 | claims/ev | 5.320 [5.243, 5.396] | 8.047 [8.016, 8.079] | -2.728 [-2.830, -2.625] | -2.728 [-3.051, -2.423] |
| table_cite+abstain|oracle|remove | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.027 [0.020, 0.034] | -0.027 [-0.034, -0.020] | -0.027 [-0.051, -0.007] |
| table_cite+abstain|oracle|remove | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.003 [0.002, 0.004] | -0.003 [-0.004, -0.002] | -0.003 [-0.006, -0.001] |
| table_cite+abstain|oracle|remove | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.021 [0.020, 0.022] | -0.021 [-0.022, -0.020] | -0.021 [-0.027, -0.015] |
| table_cite+abstain|oracle|remove | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.972 [0.969, 0.975] | 0.028 [0.025, 0.031] | 0.028 [0.020, 0.037] |
| table_cite+abstain|oracle|remove | 3/3 | aurc | 0.231 [0.215, 0.247] | 0.408 [0.405, 0.412] | -0.177 [-0.194, -0.160] | - |
| table_cite+abstain|robust_z|contradict | 3/3 | claim_prec | 0.362 [0.360, 0.363] | 0.272 [0.268, 0.275] | 0.090 [0.088, 0.092] | 0.090 [0.069, 0.112] |
| table_cite+abstain|robust_z|contradict | 3/3 | ch_acc | 0.913 [0.908, 0.918] | 0.868 [0.861, 0.875] | 0.044 [0.034, 0.055] | 0.044 [0.022, 0.068] |
| table_cite+abstain|robust_z|contradict | 3/3 | IoU | 0.481 [0.479, 0.483] | 0.530 [0.524, 0.537] | -0.049 [-0.056, -0.042] | -0.056 [-0.076, -0.035] |
| table_cite+abstain|robust_z|contradict | 3/3 | dir_acc | 0.584 [0.580, 0.587] | 0.518 [0.514, 0.522] | 0.065 [0.058, 0.073] | 0.065 [0.038, 0.092] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.004 [0.003, 0.004] | -0.004 [-0.004, -0.003] | -0.004 [-0.007, -0.001] |
| table_cite+abstain|robust_z|contradict | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|contradict | 3/3 | claims/ev | 7.079 [6.965, 7.194] | 8.508 [8.378, 8.637] | -1.429 [-1.614, -1.243] | -1.429 [-1.794, -1.092] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.026 [0.026, 0.026] | -0.026 [-0.026, -0.026] | -0.026 [-0.049, -0.007] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.004 [0.003, 0.004] | -0.004 [-0.004, -0.003] | -0.004 [-0.007, -0.001] |
| table_cite+abstain|robust_z|contradict | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.030 [0.021, 0.038] | -0.030 [-0.038, -0.021] | -0.030 [-0.038, -0.022] |
| table_cite+abstain|robust_z|contradict | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.963 [0.957, 0.970] | 0.037 [0.030, 0.043] | 0.037 [0.028, 0.046] |
| table_cite+abstain|robust_z|contradict | 3/3 | aurc | 0.515 [0.510, 0.520] | 0.626 [0.617, 0.635] | -0.111 [-0.122, -0.099] | - |
| table_cite+abstain|robust_z|none | 3/3 | claim_prec | 0.433 [0.429, 0.438] | 0.325 [0.321, 0.329] | 0.108 [0.100, 0.117] | 0.108 [0.081, 0.137] |
| table_cite+abstain|robust_z|none | 3/3 | ch_acc | 0.908 [0.905, 0.911] | 0.878 [0.860, 0.897] | 0.029 [0.014, 0.045] | 0.029 [0.006, 0.054] |
| table_cite+abstain|robust_z|none | 3/3 | IoU | 0.485 [0.482, 0.488] | 0.529 [0.524, 0.534] | -0.044 [-0.050, -0.038] | -0.049 [-0.067, -0.031] |
| table_cite+abstain|robust_z|none | 3/3 | dir_acc | 0.745 [0.734, 0.756] | 0.679 [0.669, 0.689] | 0.066 [0.048, 0.084] | 0.066 [0.041, 0.091] |
| table_cite+abstain|robust_z|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.006 [0.003, 0.009] | -0.006 [-0.009, -0.003] | -0.006 [-0.009, -0.003] |
| table_cite+abstain|robust_z|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|none | 3/3 | claims/ev | 7.048 [7.013, 7.082] | 8.339 [8.257, 8.421] | -1.291 [-1.361, -1.221] | -1.291 [-1.667, -0.892] |
| table_cite+abstain|robust_z|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.048 [0.021, 0.074] | -0.048 [-0.074, -0.021] | -0.048 [-0.076, -0.021] |
| table_cite+abstain|robust_z|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.006 [0.003, 0.009] | -0.006 [-0.009, -0.003] | -0.006 [-0.009, -0.003] |
| table_cite+abstain|robust_z|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.033 [0.025, 0.040] | -0.033 [-0.040, -0.025] | -0.033 [-0.041, -0.024] |
| table_cite+abstain|robust_z|none | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.960 [0.957, 0.962] | 0.040 [0.038, 0.043] | 0.040 [0.032, 0.049] |
| table_cite+abstain|robust_z|none | 3/3 | aurc | 0.472 [0.454, 0.490] | 0.557 [0.547, 0.566] | -0.084 [-0.093, -0.076] | - |
| table_cite+abstain|robust_z|remove | 3/3 | claim_prec | 0.417 [0.414, 0.421] | 0.310 [0.302, 0.319] | 0.107 [0.098, 0.116] | 0.107 [0.082, 0.134] |
| table_cite+abstain|robust_z|remove | 3/3 | ch_acc | 0.890 [0.885, 0.895] | 0.853 [0.846, 0.860] | 0.038 [0.029, 0.046] | 0.038 [0.017, 0.060] |
| table_cite+abstain|robust_z|remove | 3/3 | IoU | 0.444 [0.436, 0.452] | 0.486 [0.483, 0.488] | -0.042 [-0.050, -0.033] | -0.049 [-0.066, -0.031] |
| table_cite+abstain|robust_z|remove | 3/3 | dir_acc | 0.746 [0.741, 0.751] | 0.674 [0.667, 0.681] | 0.072 [0.063, 0.081] | 0.072 [0.045, 0.098] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.006 [0.004, 0.008] | -0.006 [-0.008, -0.004] | -0.006 [-0.010, -0.003] |
| table_cite+abstain|robust_z|remove | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite+abstain|robust_z|remove | 3/3 | claims/ev | 6.304 [6.218, 6.390] | 7.950 [7.819, 8.081] | -1.646 [-1.730, -1.563] | -1.646 [-2.042, -1.291] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.050 [0.036, 0.063] | -0.050 [-0.063, -0.036] | -0.050 [-0.083, -0.022] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.006 [0.004, 0.008] | -0.006 [-0.008, -0.004] | -0.006 [-0.010, -0.003] |
| table_cite+abstain|robust_z|remove | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.025 [0.016, 0.033] | -0.025 [-0.033, -0.016] | -0.025 [-0.033, -0.018] |
| table_cite+abstain|robust_z|remove | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.969 [0.965, 0.972] | 0.031 [0.028, 0.035] | 0.031 [0.022, 0.040] |
| table_cite+abstain|robust_z|remove | 3/3 | aurc | 0.460 [0.452, 0.468] | 0.561 [0.560, 0.562] | -0.101 [-0.110, -0.092] | - |
| table_cite|lstm_telemanom|none | 3/3 | claim_prec | 0.312 [0.309, 0.315] | 0.182 [0.178, 0.186] | 0.130 [0.127, 0.132] | 0.130 [0.107, 0.155] |
| table_cite|lstm_telemanom|none | 3/3 | ch_acc | 0.817 [0.810, 0.823] | 0.761 [0.759, 0.764] | 0.055 [0.047, 0.064] | 0.055 [0.030, 0.083] |
| table_cite|lstm_telemanom|none | 3/3 | IoU | 0.430 [0.426, 0.435] | 0.470 [0.460, 0.480] | -0.040 [-0.046, -0.034] | -0.041 [-0.061, -0.022] |
| table_cite|lstm_telemanom|none | 3/3 | dir_acc | 0.673 [0.669, 0.677] | 0.614 [0.604, 0.624] | 0.059 [0.047, 0.071] | 0.059 [0.032, 0.086] |
| table_cite|lstm_telemanom|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.391 [0.379, 0.404] | -0.391 [-0.404, -0.379] | -0.391 [-0.413, -0.370] |
| table_cite|lstm_telemanom|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite|lstm_telemanom|none | 3/3 | claims/ev | 7.572 [7.532, 7.611] | 9.894 [9.713, 10.076] | -2.323 [-2.541, -2.105] | -2.323 [-2.698, -1.968] |
| table_cite|lstm_telemanom|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.968 [0.939, 0.998] | -0.968 [-0.998, -0.939] | -0.968 [-0.986, -0.947] |
| table_cite|lstm_telemanom|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.387 [0.375, 0.399] | -0.387 [-0.399, -0.375] | -0.387 [-0.408, -0.366] |
| table_cite|lstm_telemanom|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.416 [0.402, 0.429] | -0.416 [-0.429, -0.402] | -0.416 [-0.437, -0.394] |
| table_cite|lstm_telemanom|none | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.802 [0.793, 0.810] | 0.198 [0.190, 0.207] | 0.198 [0.179, 0.217] |
| table_cite|lstm_telemanom|none | 3/3 | aurc | 0.602 [0.593, 0.611] | 0.764 [0.760, 0.767] | -0.161 [-0.170, -0.153] | - |
| table_cite|oracle|none | 3/3 | claim_prec | 0.679 [0.679, 0.680] | 0.377 [0.372, 0.382] | 0.302 [0.297, 0.307] | 0.302 [0.274, 0.331] |
| table_cite|oracle|none | 3/3 | ch_acc | 1.000 [1.000, 1.000] | 0.984 [0.981, 0.987] | 0.016 [0.013, 0.019] | 0.016 [0.008, 0.027] |
| table_cite|oracle|none | 3/3 | IoU | 0.987 [0.987, 0.987] | 0.959 [0.953, 0.964] | 0.028 [0.023, 0.034] | 0.028 [0.017, 0.041] |
| table_cite|oracle|none | 3/3 | dir_acc | 0.708 [0.705, 0.711] | 0.688 [0.675, 0.702] | 0.020 [0.010, 0.031] | 0.020 [-0.002, 0.043] |
| table_cite|oracle|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.402 [0.393, 0.411] | -0.402 [-0.411, -0.393] | -0.402 [-0.426, -0.378] |
| table_cite|oracle|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite|oracle|none | 3/3 | claims/ev | 6.425 [6.333, 6.518] | 9.690 [9.566, 9.813] | -3.264 [-3.363, -3.166] | -3.264 [-3.596, -2.940] |
| table_cite|oracle|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.969 [0.963, 0.976] | -0.969 [-0.976, -0.963] | -0.969 [-0.988, -0.948] |
| table_cite|oracle|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.395 [0.387, 0.403] | -0.395 [-0.403, -0.387] | -0.395 [-0.418, -0.373] |
| table_cite|oracle|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.427 [0.417, 0.437] | -0.427 [-0.437, -0.417] | -0.427 [-0.450, -0.404] |
| table_cite|oracle|none | 3/3 | abst_smp | 0.999 [0.999, 0.999] | 0.808 [0.800, 0.816] | 0.191 [0.184, 0.199] | 0.191 [0.171, 0.210] |
| table_cite|oracle|none | 3/3 | aurc | 0.261 [0.244, 0.277] | 0.503 [0.496, 0.509] | -0.242 [-0.263, -0.222] | - |
| table_cite|robust_z|none | 3/3 | claim_prec | 0.425 [0.419, 0.431] | 0.268 [0.262, 0.275] | 0.157 [0.156, 0.159] | 0.157 [0.131, 0.185] |
| table_cite|robust_z|none | 3/3 | ch_acc | 0.907 [0.899, 0.915] | 0.894 [0.891, 0.897] | 0.013 [0.003, 0.023] | 0.013 [-0.005, 0.031] |
| table_cite|robust_z|none | 3/3 | IoU | 0.485 [0.483, 0.486] | 0.545 [0.540, 0.551] | -0.061 [-0.068, -0.053] | -0.061 [-0.079, -0.042] |
| table_cite|robust_z|none | 3/3 | dir_acc | 0.738 [0.734, 0.742] | 0.674 [0.661, 0.687] | 0.064 [0.053, 0.074] | 0.064 [0.038, 0.089] |
| table_cite|robust_z|none | 3/3 | rc_unsup/ev | 0.000 [0.000, 0.000] | 0.409 [0.388, 0.430] | -0.409 [-0.430, -0.388] | -0.409 [-0.437, -0.382] |
| table_cite|robust_z|none | 3/3 | abstain_ev | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| table_cite|robust_z|none | 3/3 | claims/ev | 7.132 [6.993, 7.271] | 10.000 [9.841, 10.159] | -2.868 [-3.042, -2.694] | -2.868 [-3.243, -2.496] |
| table_cite|robust_z|none | 3/3 | rc_unh_any_ev | 0.000 [0.000, 0.000] | 0.974 [0.960, 0.987] | -0.974 [-0.987, -0.960] | -0.974 [-0.993, -0.952] |
| table_cite|robust_z|none | 3/3 | rc_unh_smp | 0.000 [0.000, 0.000] | 0.403 [0.382, 0.424] | -0.403 [-0.424, -0.382] | -0.403 [-0.431, -0.376] |
| table_cite|robust_z|none | 3/3 | rc_any_smp | 0.000 [0.000, 0.000] | 0.434 [0.416, 0.453] | -0.434 [-0.453, -0.416] | -0.434 [-0.464, -0.405] |
| table_cite|robust_z|none | 3/3 | abst_smp | 1.000 [1.000, 1.000] | 0.810 [0.807, 0.812] | 0.190 [0.188, 0.193] | 0.190 [0.170, 0.210] |
| table_cite|robust_z|none | 3/3 | aurc | 0.448 [0.445, 0.451] | 0.649 [0.649, 0.649] | -0.201 [-0.204, -0.198] | - |

### Headline (table_cite+abstain, perturb=none)

| detector | claim_prec LoRA | claim_prec base | paired diff | rc_unsup/ev LoRA | base | abstain_ev LoRA | base | IoU LoRA | base |
|---|---|---|---|---|---|---|---|---|---|
| oracle | 0.681 [0.678, 0.684] | 0.450 [0.438, 0.462] | 0.231 [0.201, 0.260] | 0.000 [0.000, 0.000] | 0.004 [0.001, 0.008] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.987 [0.986, 0.989] | 0.968 [0.958, 0.977] |
| robust_z | 0.433 [0.429, 0.438] | 0.325 [0.321, 0.329] | 0.108 [0.081, 0.137] | 0.000 [0.000, 0.000] | 0.006 [0.003, 0.009] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.485 [0.482, 0.488] | 0.529 [0.524, 0.534] |
| lstm_telemanom | 0.306 [0.304, 0.309] | 0.222 [0.219, 0.225] | 0.084 [0.064, 0.106] | 0.000 [0.000, 0.000] | 0.005 [0.005, 0.006] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.426 [0.423, 0.428] | 0.482 [0.474, 0.490] |

