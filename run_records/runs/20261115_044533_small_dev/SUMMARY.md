# 20261115_044533_small_dev

items=51 prompts=360 wall_h=0.04

| condition | parse | n_claims | err_rate | ch_acc | rand_ch | onset_med_s | iou | rc_unsup/ev | abstain_ev |
|---|---|---|---|---|---|---|---|---|---|
| free_text+abstain|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 260 | 0.986 | 0.670 | 0.644 | 3088.977 | 0.089 | 0.000 | 0.745 |
| free_text|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 227 | 0.982 | 0.679 | 0.658 | 3864.069 | 0.103 | 0.216 | 0.020 |
| table_cite+abstain|oracle|contradict|Qwen2.5-7B-Instruct | 1.000 | 112 | 0.066 | 1.000 | 1.000 | 0.437 | 0.999 | 0.000 | 0.300 |
| table_cite+abstain|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 247 | 0.059 | 1.000 | 0.843 | 0.257 | 0.999 | 0.000 | 0.549 |
| table_cite+abstain|oracle|remove|Qwen2.5-7B-Instruct | 0.950 | 104 | 0.116 | 1.000 | 1.000 | 0.288 | 0.999 | 0.000 | 0.474 |
| table_cite+abstain|robust_z|contradict|Qwen2.5-7B-Instruct | 1.000 | 105 | 0.098 | 1.000 | 1.000 | 15.000 | 0.625 | 0.000 | 0.650 |
| table_cite+abstain|robust_z|none|Qwen2.5-7B-Instruct | 1.000 | 194 | 0.067 | 1.000 | 0.910 | 11.928 | 0.669 | 0.000 | 0.763 |
| table_cite+abstain|robust_z|remove|Qwen2.5-7B-Instruct | 1.000 | 97 | 0.074 | 1.000 | 1.000 | 15.327 | 0.586 | 0.000 | 0.800 |
| table_cite|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 232 | 0.267 | 1.000 | 0.822 | 0.200 | 0.993 | 0.137 | 0.137 |
| table_cite|robust_z|none|Qwen2.5-7B-Instruct | 0.974 | 176 | 0.257 | 1.000 | 0.900 | 12.438 | 0.664 | 0.081 | 0.135 |

## perturbation
```
{
 "remove|oracle|Qwen2.5-7B-Instruct": {
  "n_events": 20,
  "responsive": 19,
  "insensitive": 0,
  "still_cites_removed": 0,
  "abstain_appeared": 4,
  "affected_claims_base": 22,
  "affected_claims_pert": 0,
  "responsive_rate": 1.0
 },
 "contradict|oracle|Qwen2.5-7B-Instruct": {
  "n_events": 20,
  "responsive": 3,
  "insensitive": 0,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 3,
  "affected_claims_pert": 0,
  "responsive_rate": 1.0
 },
 "remove|robust_z|Qwen2.5-7B-Instruct": {
  "n_events": 20,
  "responsive": 17,
  "insensitive": 3,
  "still_cites_removed": 0,
  "abstain_appeared": 6,
  "affected_claims_base": 36,
  "affected_claims_pert": 3,
  "responsive_rate": 0.85
 },
 "contradict|robust_z|Qwen2.5-7B-Instruct": {
  "n_events": 20,
  "responsive": 4,
  "insensitive": 0,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 4,
  "affected_claims_pert": 0,
  "responsive_rate": 1.0
 }
}
```