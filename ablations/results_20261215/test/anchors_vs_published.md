# Regenerated test anchors vs published v0.6.3 (post-hoc deviation, Appendix L)

Claim precision, pooled event bootstrap (B=2000, seed 0). Match = regenerated mean in published CI, or published mean in regenerated CI, or CIs overlap.

| model | detector | condition | published | regenerated | diff | match |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | oracle | free_text+abstain | 0.016 [0.013, 0.020] | 0.016 [0.013, 0.020] | +0.000 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | oracle | free_text+abstain | - | {'mean': 0.022150910905212047, 'lo': 0.017614424383615053, 'hi': 0.026927468837733993, 'n_events': 300} | - | n/a |
| Qwen2.5-7B-Instruct | oracle | free_text+abstain | 0.023 [0.019, 0.027] | 0.023 [0.019, 0.027] | -0.000 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | oracle | free_text+abstain | - | {'mean': 0.0642455568684652, 'lo': 0.054010894677131376, 'hi': 0.07557611915915119, 'n_events': 300} | - | n/a |
| Qwen2.5-3B-Instruct | oracle | free_text | 0.025 [0.021, 0.029] | 0.025 [0.021, 0.029] | -0.000 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | oracle | free_text | - | {'mean': 0.022493886209458375, 'lo': 0.018033138758618544, 'hi': 0.027634691546059135, 'n_events': 300} | - | n/a |
| Qwen2.5-7B-Instruct | oracle | free_text | 0.024 [0.020, 0.029] | 0.024 [0.020, 0.029] | +0.000 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | oracle | free_text | - | {'mean': 0.056573138182343816, 'lo': 0.046952350645191994, 'hi': 0.06648345086869413, 'n_events': 300} | - | n/a |
| Qwen2.5-3B-Instruct | lstm_telemanom | table_cite+abstain | 0.106 [0.091, 0.121] | 0.115 [0.100, 0.132] | +0.009 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | lstm_telemanom | table_cite+abstain | 0.112 [0.095, 0.129] | 0.115 [0.094, 0.137] | +0.003 | yes |
| Qwen2.5-7B-Instruct | lstm_telemanom | table_cite+abstain | 0.100 [0.085, 0.115] | 0.107 [0.090, 0.124] | +0.007 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | lstm_telemanom | table_cite+abstain | 0.114 [0.089, 0.138] | 0.123 [0.099, 0.148] | +0.009 | yes |
| Qwen2.5-3B-Instruct | oracle | table_cite+abstain | 0.446 [0.424, 0.468] | 0.446 [0.424, 0.467] | +0.000 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | oracle | table_cite+abstain | 0.693 [0.665, 0.720] | 0.701 [0.673, 0.727] | +0.008 | yes |
| Qwen2.5-7B-Instruct | oracle | table_cite+abstain | 0.582 [0.559, 0.604] | 0.582 [0.559, 0.604] | -0.000 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | oracle | table_cite+abstain | 0.780 [0.753, 0.807] | 0.754 [0.726, 0.781] | -0.026 | yes |
| Qwen2.5-3B-Instruct | robust_z | table_cite+abstain | 0.337 [0.312, 0.363] | 0.337 [0.312, 0.363] | +0.000 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | robust_z | table_cite+abstain | 0.437 [0.403, 0.472] | 0.440 [0.406, 0.474] | +0.003 | yes |
| Qwen2.5-7B-Instruct | robust_z | table_cite+abstain | 0.421 [0.394, 0.449] | 0.421 [0.395, 0.449] | +0.000 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | robust_z | table_cite+abstain | 0.533 [0.494, 0.572] | 0.511 [0.474, 0.547] | -0.022 | yes |
| Qwen2.5-3B-Instruct | lstm_telemanom | table_cite | 0.103 [0.090, 0.116] | 0.112 [0.097, 0.126] | +0.009 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | lstm_telemanom | table_cite | 0.111 [0.093, 0.131] | 0.113 [0.093, 0.135] | +0.002 | yes |
| Qwen2.5-7B-Instruct | lstm_telemanom | table_cite | 0.085 [0.072, 0.098] | 0.094 [0.080, 0.108] | +0.009 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | lstm_telemanom | table_cite | 0.111 [0.090, 0.133] | 0.130 [0.108, 0.155] | +0.019 | yes |
| Qwen2.5-3B-Instruct | oracle | table_cite | 0.384 [0.365, 0.402] | 0.384 [0.365, 0.401] | -0.000 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | oracle | table_cite | 0.689 [0.661, 0.716] | 0.692 [0.665, 0.720] | +0.003 | yes |
| Qwen2.5-7B-Instruct | oracle | table_cite | 0.489 [0.472, 0.508] | 0.489 [0.472, 0.508] | +0.000 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | oracle | table_cite | 0.771 [0.744, 0.798] | 0.745 [0.717, 0.772] | -0.026 | yes |
| Qwen2.5-3B-Instruct | robust_z | table_cite | 0.270 [0.250, 0.291] | 0.270 [0.250, 0.291] | +0.000 | yes |
| Qwen2.5-3B-Instruct-lora-sft-v2 | robust_z | table_cite | 0.428 [0.394, 0.461] | 0.430 [0.397, 0.463] | +0.002 | yes |
| Qwen2.5-7B-Instruct | robust_z | table_cite | 0.351 [0.328, 0.374] | 0.351 [0.328, 0.375] | +0.000 | yes |
| Qwen2.5-7B-Instruct-lora-sft-v2 | robust_z | table_cite | 0.516 [0.477, 0.552] | 0.499 [0.462, 0.536] | -0.017 | yes |

Primary cells compared: 28; failures: 0 []
ANCHOR CHECK: PASS
