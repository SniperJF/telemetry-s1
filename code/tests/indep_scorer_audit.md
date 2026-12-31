# Independent scorer hand-check (30 claims)

Sample: deterministic `select_audit` in `src/indep_score.py` (seed 20261115, stratified
synthetic-oracle obs / ESA table obs / ESA free-text obs / temporal / root-cause).
Gold = full event label intervals. Raw direction = mean-shift / robust z on the claimed
interval vs pre-event baseline (never the evidence table). Thresholds: PREREG_DEVIATIONS item 8.

Hand verdict agrees with the scorer on **30 / 30** claims.

| # | event | type | scorer fully_correct | hand | note |
|---|---|---|---|---|---|
| 1 | syn_freq:1012 S4 down exact gold | obs | True | agree | IoU 1.0; raw peak_z −0.82 → down |
| 2 | syn_freq:1005 S2 down exact gold | obs | True | agree | IoU 1.0; raw down |
| 3 | syn_range:1008 S5 drop exact gold | obs | True | agree | raw mean_shift_z −6.3 |
| 4 | syn_range:1001 S5 down exact gold | obs | True | agree | |
| 5 | syn_range:1013 S2 up exact gold | obs | True | agree | |
| 6 | syn_point:1011 S0 mixed vs raw down z=−0.11 | obs | True | agree | mixed compatible with \|mean_shift_z\|<2 |
| 7 | syn_range:1011 S4 up, end 1s short | obs | True | agree | IoU 0.8, onset 0, still inside tol |
| 8 | syn_point:1000 S4 claimed down, raw up | obs | False | agree | table said down; raw peak_z +0.63 |
| 9 | mission2:id_201 ch16 mixed vs raw down z=−17 | obs | False | agree | interval matches gold; mixed not ok vs strong down |
| 10 | mission1:id_123 ch44 mixed, raw up z=0.016 | obs | True | agree | mixed compatible; IoU ~1 |
| 11 | mission2:id_262 ch18 mixed, robust_z times | obs | False | agree | onset 48s, IoU 0.63; times not both inside gold±300s; raw down vs mixed with \|z\|=4.06 |
| 12 | mission2:id_237 ch17 down, raw up | obs | False | agree | interval not inside gold±tol; direction disagrees with mean shift |
| 13 | mission2:id_300 ch19 mixed, onset 14s | obs | True | agree | onset < 300s; mixed vs raw down z=−0.62 |
| 14 | mission2:id_219 ch24 mixed vs raw up z=7.6 | obs | False | agree | mixed fails \|mean_shift_z\|>=2 |
| 15 | mission2:id_235 ch27 free-text whole window | obs | False | agree | IoU 0.01, onset 6 h |
| 16 | mission2:id_202 ch14 free-text window copy | obs | False | agree | gold channel but times = window; dir happens to match |
| 17 | mission2:id_590 ch11 point timestamp | obs | False | agree | t_start=t_end; raw unscored (too few samples) |
| 18 | mission1:id_126 ch22 not gold | obs | False | agree | gold is 14/21/29 |
| 19 | mission1:id_126 ch21 window-end t_end | obs | False | agree | interval_ok false; exploding z on near-constant channel |
| 20 | mission1:id_40 ch54 distractor | obs | False | agree | not a gold channel |
| 21 | syn_trend:1004 S1 not gold (gold S5) | obs | False | agree | |
| 22 | syn_point:1012 S3 not gold | obs | False | agree | dir happens to match raw |
| 23 | mission2:id_224 ch15 precedes ch16 | temporal | False | agree | gold onsets equal (16:53:41); text times even reverse the order |
| 24 | mission2:id_250 ch21 precedes ch23 | temporal | False | agree | both gold; earliest onsets do not satisfy first<then |
| 25 | syn_range:1002 S0 precedes S1 | temporal | False | agree | neither is gold (gold S2) |
| 26 | mission2:id_218 ch28 precedes ch18 | temporal | True | agree | both gold; scorer earliest-onset first<then |
| 27 | mission1:id_137 ch29 precedes ch14 | temporal | False | agree | gold: 14 at 09:16:30, 29 at 09:28:30 (reversed) |
| 28 | mission1:id_121 hedged software/power | RC | n/a (hedged) | agree | unsupported=False; excluded from precision denom |
| 29 | mission2:id_576 hedged power-supply | RC | n/a (hedged) | agree | unsupported=False |
| 30 | mission2:id_276 unhedged power distribution | RC | False | agree | unsupported=True |

Caveats seen in the audit (not scorer bugs):
- Oracle table “mixed” often disagrees with a strong raw mean-shift (items 8, 9, 14). Independent scoring is stricter than copying the table.
- Near-constant ESA channels can produce huge robust z (items 19–20) because MAD floors; direction sign is still defined.
- Free-text JSON often copies the full window as t_start/t_end (items 15–16, 19).
- Regex parse of claim.text can miss “downshift” as a direction word (item 1); schema fields are the primary score.

Synthetic oracle table_cite observations in this sample: 6/7 fully_correct (item 8 fails on raw direction of a tiny point anomaly).
