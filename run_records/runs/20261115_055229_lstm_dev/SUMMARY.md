# 20261115_055229_lstm_dev

items=223 prompts=876 wall_h=0.09

| condition | parse | n_claims | err_rate | ch_acc | rand_ch | onset_med_s | iou | rc_unsup/ev | abstain_ev |
|---|---|---|---|---|---|---|---|---|---|
| table_cite+abstain|lstm_telemanom|contradict|Qwen2.5-3B-Instruct | 1.000 | 769 | 0.184 | 0.816 | 0.513 | 17.661 | 0.523 | 0.000 | 1.000 |
| table_cite+abstain|lstm_telemanom|contradict|Qwen2.5-7B-Instruct | 0.995 | 1069 | 0.091 | 0.800 | 0.533 | 19.782 | 0.516 | 0.000 | 0.818 |
| table_cite+abstain|lstm_telemanom|contradict|Qwen3-8B | 1.000 | 1108 | 0.096 | 0.788 | 0.526 | 17.913 | 0.537 | 0.000 | 0.973 |
| table_cite+abstain|lstm_telemanom|none|Qwen2.5-3B-Instruct | 1.000 | 762 | 0.170 | 0.815 | 0.515 | 16.698 | 0.540 | 0.000 | 0.995 |
| table_cite+abstain|lstm_telemanom|none|Qwen2.5-7B-Instruct | 1.000 | 1070 | 0.078 | 0.793 | 0.530 | 19.185 | 0.511 | 0.000 | 0.805 |
| table_cite+abstain|lstm_telemanom|none|Qwen3-8B | 1.000 | 1097 | 0.092 | 0.784 | 0.527 | 17.901 | 0.543 | 0.000 | 0.968 |
| table_cite+abstain|lstm_telemanom|remove|Qwen2.5-3B-Instruct | 1.000 | 768 | 0.162 | 0.814 | 0.533 | 17.904 | 0.519 | 0.000 | 0.991 |
| table_cite+abstain|lstm_telemanom|remove|Qwen2.5-7B-Instruct | 1.000 | 997 | 0.102 | 0.780 | 0.536 | 22.647 | 0.481 | 0.000 | 0.817 |
| table_cite+abstain|lstm_telemanom|remove|Qwen3-8B | 1.000 | 1051 | 0.105 | 0.789 | 0.537 | 21.261 | 0.495 | 0.000 | 0.981 |
| table_cite|lstm_telemanom|none|Qwen2.5-3B-Instruct | 1.000 | 1032 | 0.329 | 0.806 | 0.518 | 17.088 | 0.530 | 0.281 | 0.919 |
| table_cite|lstm_telemanom|none|Qwen2.5-7B-Instruct | 0.991 | 967 | 0.269 | 0.770 | 0.526 | 19.349 | 0.498 | 0.105 | 0.073 |
| table_cite|lstm_telemanom|none|Qwen3-8B | 1.000 | 1142 | 0.269 | 0.789 | 0.528 | 18.678 | 0.517 | 0.579 | 0.195 |

## perturbation
```
{
 "remove|lstm_telemanom|Qwen2.5-7B-Instruct": {
  "n_events": 213,
  "responsive": 127,
  "insensitive": 58,
  "still_cites_removed": 1,
  "abstain_appeared": 30,
  "affected_claims_base": 363,
  "affected_claims_pert": 97,
  "responsive_rate": 0.6864864864864865
 },
 "contradict|lstm_telemanom|Qwen2.5-7B-Instruct": {
  "n_events": 221,
  "responsive": 129,
  "insensitive": 2,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 131,
  "affected_claims_pert": 0,
  "responsive_rate": 0.9847328244274809
 },
 "remove|lstm_telemanom|Qwen2.5-3B-Instruct": {
  "n_events": 213,
  "responsive": 94,
  "insensitive": 23,
  "still_cites_removed": 5,
  "abstain_appeared": 1,
  "affected_claims_base": 345,
  "affected_claims_pert": 45,
  "responsive_rate": 0.8034188034188035
 },
 "contradict|lstm_telemanom|Qwen2.5-3B-Instruct": {
  "n_events": 221,
  "responsive": 66,
  "insensitive": 4,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 70,
  "affected_claims_pert": 0,
  "responsive_rate": 0.9428571428571428
 },
 "remove|lstm_telemanom|Qwen3-8B": {
  "n_events": 213,
  "responsive": 124,
  "insensitive": 48,
  "still_cites_removed": 0,
  "abstain_appeared": 6,
  "affected_claims_base": 502,
  "affected_claims_pert": 85,
  "responsive_rate": 0.7209302325581395
 },
 "contradict|lstm_telemanom|Qwen3-8B": {
  "n_events": 221,
  "responsive": 111,
  "insensitive": 1,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 112,
  "affected_claims_pert": 0,
  "responsive_rate": 0.9910714285714286
 }
}
```