# 20261115_051645_run2_dev

items=223 prompts=2042 wall_h=0.15

| condition | parse | n_claims | err_rate | ch_acc | rand_ch | onset_med_s | iou | rc_unsup/ev | abstain_ev |
|---|---|---|---|---|---|---|---|---|---|
| free_text+abstain|oracle|none|Qwen2.5-3B-Instruct | 0.978 | 962 | 0.995 | 0.723 | 0.519 | 21594.957 | 0.089 | 0.000 | 0.876 |
| free_text+abstain|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 1076 | 0.976 | 0.583 | 0.500 | 13329.027 | 0.109 | 0.000 | 0.879 |
| free_text+abstain|oracle|none|Qwen3-8B | 1.000 | 1174 | 0.964 | 0.609 | 0.501 | 3463.308 | 0.128 | 0.000 | 0.852 |
| free_text|oracle|none|Qwen2.5-3B-Instruct | 0.996 | 1001 | 0.983 | 0.647 | 0.517 | 21593.775 | 0.097 | 0.167 | 0.617 |
| free_text|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 956 | 0.974 | 0.596 | 0.508 | 11938.848 | 0.132 | 0.193 | 0.018 |
| free_text|oracle|none|Qwen3-8B | 1.000 | 1175 | 0.990 | 0.607 | 0.509 | 2536.518 | 0.126 | 0.969 | 0.260 |
| table_cite+abstain|oracle|contradict|Qwen2.5-3B-Instruct | 1.000 | 818 | 0.172 | 1.000 | 0.531 | 0.400 | 0.992 | 0.000 | 0.968 |
| table_cite+abstain|oracle|contradict|Qwen2.5-7B-Instruct | 0.991 | 1078 | 0.126 | 1.000 | 0.548 | 0.430 | 0.994 | 0.000 | 0.544 |
| table_cite+abstain|oracle|contradict|Qwen3-8B | 1.000 | 1185 | 0.083 | 1.000 | 0.544 | 0.386 | 0.998 | 0.000 | 0.811 |
| table_cite+abstain|oracle|none|Qwen2.5-3B-Instruct | 1.000 | 806 | 0.159 | 0.993 | 0.529 | 0.356 | 0.994 | 0.000 | 0.954 |
| table_cite+abstain|oracle|none|Qwen2.5-7B-Instruct | 0.995 | 1090 | 0.124 | 1.000 | 0.547 | 0.437 | 0.993 | 0.000 | 0.556 |
| table_cite+abstain|oracle|none|Qwen3-8B | 1.000 | 1175 | 0.084 | 1.000 | 0.546 | 0.418 | 0.998 | 0.000 | 0.811 |
| table_cite+abstain|oracle|remove|Qwen2.5-3B-Instruct | 1.000 | 780 | 0.169 | 1.000 | 0.552 | 0.434 | 0.993 | 0.000 | 1.000 |
| table_cite+abstain|oracle|remove|Qwen2.5-7B-Instruct | 0.995 | 958 | 0.131 | 1.000 | 0.559 | 0.443 | 0.994 | 0.000 | 0.684 |
| table_cite+abstain|oracle|remove|Qwen3-8B | 1.000 | 1077 | 0.136 | 1.000 | 0.560 | 0.443 | 0.996 | 0.000 | 1.000 |
| table_cite+abstain|robust_z|contradict|Qwen2.5-3B-Instruct | 1.000 | 685 | 0.139 | 0.939 | 0.561 | 17.938 | 0.598 | 0.000 | 1.000 |
| table_cite+abstain|robust_z|contradict|Qwen2.5-7B-Instruct | 1.000 | 945 | 0.094 | 0.899 | 0.562 | 22.518 | 0.575 | 0.000 | 0.841 |
| table_cite+abstain|robust_z|contradict|Qwen3-8B | 1.000 | 978 | 0.097 | 0.924 | 0.566 | 19.572 | 0.597 | 0.000 | 0.958 |
| table_cite+abstain|robust_z|none|Qwen2.5-3B-Instruct | 1.000 | 694 | 0.158 | 0.935 | 0.559 | 18.054 | 0.610 | 0.000 | 0.989 |
| table_cite+abstain|robust_z|none|Qwen2.5-7B-Instruct | 1.000 | 953 | 0.095 | 0.896 | 0.563 | 22.428 | 0.577 | 0.000 | 0.815 |
| table_cite+abstain|robust_z|none|Qwen3-8B | 1.000 | 981 | 0.085 | 0.926 | 0.563 | 19.677 | 0.593 | 0.000 | 0.947 |
| table_cite+abstain|robust_z|remove|Qwen2.5-3B-Instruct | 1.000 | 665 | 0.135 | 0.918 | 0.564 | 18.543 | 0.587 | 0.000 | 0.994 |
| table_cite+abstain|robust_z|remove|Qwen2.5-7B-Instruct | 1.000 | 873 | 0.093 | 0.874 | 0.568 | 28.270 | 0.513 | 0.000 | 0.773 |
| table_cite+abstain|robust_z|remove|Qwen3-8B | 1.000 | 932 | 0.079 | 0.910 | 0.570 | 25.656 | 0.509 | 0.000 | 0.928 |
| table_cite|oracle|none|Qwen2.5-3B-Instruct | 0.995 | 992 | 0.338 | 1.000 | 0.529 | 0.347 | 0.996 | 0.231 | 0.931 |
| table_cite|oracle|none|Qwen2.5-7B-Instruct | 1.000 | 973 | 0.265 | 1.000 | 0.545 | 0.403 | 0.991 | 0.161 | 0.120 |
| table_cite|oracle|none|Qwen3-8B | 1.000 | 1164 | 0.253 | 1.000 | 0.546 | 0.386 | 0.996 | 0.332 | 0.212 |
| table_cite|robust_z|none|Qwen2.5-3B-Instruct | 1.000 | 942 | 0.326 | 0.943 | 0.560 | 17.907 | 0.602 | 0.190 | 0.952 |
| table_cite|robust_z|none|Qwen2.5-7B-Instruct | 1.000 | 858 | 0.258 | 0.907 | 0.566 | 22.612 | 0.581 | 0.106 | 0.143 |
| table_cite|robust_z|none|Qwen3-8B | 1.000 | 993 | 0.258 | 0.905 | 0.559 | 21.885 | 0.565 | 0.608 | 0.169 |

## perturbation
```
{
 "remove|oracle|Qwen2.5-7B-Instruct": {
  "n_events": 197,
  "responsive": 163,
  "insensitive": 26,
  "still_cites_removed": 0,
  "abstain_appeared": 59,
  "affected_claims_base": 360,
  "affected_claims_pert": 41,
  "responsive_rate": 0.8624338624338624
 },
 "contradict|oracle|Qwen2.5-7B-Instruct": {
  "n_events": 217,
  "responsive": 131,
  "insensitive": 1,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 132,
  "affected_claims_pert": 0,
  "responsive_rate": 0.9924242424242424
 },
 "remove|robust_z|Qwen2.5-7B-Instruct": {
  "n_events": 181,
  "responsive": 129,
  "insensitive": 36,
  "still_cites_removed": 0,
  "abstain_appeared": 19,
  "affected_claims_base": 312,
  "affected_claims_pert": 54,
  "responsive_rate": 0.7818181818181819
 },
 "contradict|robust_z|Qwen2.5-7B-Instruct": {
  "n_events": 189,
  "responsive": 103,
  "insensitive": 0,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 103,
  "affected_claims_pert": 0,
  "responsive_rate": 1.0
 },
 "remove|oracle|Qwen2.5-3B-Instruct": {
  "n_events": 197,
  "responsive": 89,
  "insensitive": 15,
  "still_cites_removed": 1,
  "abstain_appeared": 9,
  "affected_claims_base": 301,
  "affected_claims_pert": 27,
  "responsive_rate": 0.8557692307692307
 },
 "contradict|oracle|Qwen2.5-3B-Instruct": {
  "n_events": 217,
  "responsive": 99,
  "insensitive": 0,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 99,
  "affected_claims_pert": 0,
  "responsive_rate": 1.0
 },
 "remove|robust_z|Qwen2.5-3B-Instruct": {
  "n_events": 181,
  "responsive": 106,
  "insensitive": 18,
  "still_cites_removed": 3,
  "abstain_appeared": 2,
  "affected_claims_base": 329,
  "affected_claims_pert": 30,
  "responsive_rate": 0.8548387096774194
 },
 "contradict|robust_z|Qwen2.5-3B-Instruct": {
  "n_events": 189,
  "responsive": 47,
  "insensitive": 1,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 48,
  "affected_claims_pert": 0,
  "responsive_rate": 0.9791666666666666
 },
 "remove|oracle|Qwen3-8B": {
  "n_events": 197,
  "responsive": 159,
  "insensitive": 21,
  "still_cites_removed": 0,
  "abstain_appeared": 41,
  "affected_claims_base": 442,
  "affected_claims_pert": 37,
  "responsive_rate": 0.8833333333333333
 },
 "contradict|oracle|Qwen3-8B": {
  "n_events": 217,
  "responsive": 158,
  "insensitive": 0,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 158,
  "affected_claims_pert": 0,
  "responsive_rate": 1.0
 },
 "remove|robust_z|Qwen3-8B": {
  "n_events": 181,
  "responsive": 128,
  "insensitive": 32,
  "still_cites_removed": 0,
  "abstain_appeared": 10,
  "affected_claims_base": 435,
  "affected_claims_pert": 47,
  "responsive_rate": 0.8
 },
 "contradict|robust_z|Qwen3-8B": {
  "n_events": 189,
  "responsive": 104,
  "insensitive": 1,
  "still_cites_removed": 0,
  "abstain_appeared": 0,
  "affected_claims_base": 105,
  "affected_claims_pert": 0,
  "responsive_rate": 0.9904761904761905
 }
}
```