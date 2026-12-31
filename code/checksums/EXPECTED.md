# Expected outputs (paper run, Nov 2026, vs. the November 23 2026 retrain)

All values come from run records (`train_summary.json`, `sft_stats.json`) and the retrain logs. Times are UTC.

## Data downloads

`checksums/data.md5` (Zenodo-published md5) and `checksums/data.sha256` (computed 2026-11-24 UTC on the retrain host).

## Splits (`sha256sum -c checksums/splits.sha256`)

All six recorded train/test index hashes reproduced exactly in the retrain (6/6 OK).

## SFT data (`configs/sft_train.yaml`)

| | paper (2026-11-15) | retrain, paper-faithful detector (default) | retrain, frozen code as-is (`SFT_VARIANT=frozen`) |
|---|---|---|---|
| items | 462 | 462 | 462 |
| prompts (train / val) | 5,251 (4,989 / 262) | 5,263 (5,001 / 262) | 5,229 (4,971 / 258) |
| val events | 23 | 23 | 23 |
| zero-observation prompt fraction | 0.156 | 0.155 | 0.330 |
| sft_train.jsonl sha256 | `c9ea63aa…94ff0e3` | `bb207f40…d2fffd5` | `5053045e…1aaa5c9` |

The sha256 does **not** reproduce. Oracle and robust-z prompts match the paper exactly in count; the LSTM-detector prompts
differ slightly, because the LSTM bank is retrained and GPU training is not bit-deterministic (RECIPE gap 3).
Why two variants: the paper's SFT data was built on 2026-11-15, when the detector called `lstm_telemanom` was the
static-threshold LSTM (now `lstm_static`, v1 bank). PREREG_DEVIATIONS item 16 (2026-11-18) reused that name for the
Telemanom NDT detector, so running the frozen `src/sft_data.py` as-is builds quite different LSTM prompts.
`tools/sft_data_paper_detector.py` rebuilds the paper's variant without touching any frozen file.

## LoRA v2 training (paper-faithful data)

| model | steps (paper / retrain) | val loss ep0 (paper / retrain) | val loss ep1 (paper / retrain) | trainable params | non-finite steps |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 535 / 538 | 0.01880 / 0.01893 | 0.01706 / 0.01801 | 40,370,176 (both) | 0 / 0 |
| Qwen2.5-3B-Instruct | 535 / 538 | 0.01970 / 0.01955 | 0.01901 / 0.01920 | 29,933,568 (both) | 0 / 0 |

Retrain wall time on one H200 NVL each: 7B 0.883 h, 3B 0.584 h.

## DEV sanity eval (retrained adapters, post-hoc, DEV only)

`configs/dev_lora_v2_retrain.yaml`, condition `table_cite+abstain`, n=8, T=0.7, seeds 0-2, 2,472 DEV prompts.
Claim precision: 3-seed mean, 95% event-bootstrap CI (2,000 resamples), as in `results/main_dev.csv`.

| model | detector | claim precision, paper | claim precision, retrain | direction acc, paper | direction acc, retrain |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | oracle | 0.765 [0.733, 0.798] | 0.751 [0.717, 0.782] | 0.794 | 0.794 |
| Qwen2.5-7B-Instruct | robust_z | 0.536 [0.492, 0.580] | 0.534 [0.490, 0.577] | 0.822 | 0.819 |
| Qwen2.5-7B-Instruct | lstm_static | 0.376 [0.338, 0.414] | 0.401 [0.361, 0.444] | 0.753 | 0.768 |
| Qwen2.5-3B-Instruct | oracle | 0.681 [0.646, 0.713] | 0.689 [0.654, 0.722] | 0.713 | 0.716 |
| Qwen2.5-3B-Instruct | robust_z | 0.433 [0.392, 0.473] | 0.442 [0.400, 0.484] | 0.745 | 0.745 |
| Qwen2.5-3B-Instruct | lstm_static | 0.306 [0.277, 0.338] | 0.334 [0.301, 0.368] | 0.675 | 0.691 |

Every retrained value is inside the paper's 95% CI. 0 malformed outputs. `lstm_static` = the detector the Nov 16 DEV eval called `lstm_telemanom`.
