# Telemetry S1: how to regenerate the LoRA v2 adapters and the locked-test runs

Written 2026-11-23 (America/Los_Angeles) by the authors after the cloud GPU instance that held the project was deleted. Everything below comes from files that survived. Each value
cites the file it was taken from (paths are relative to this repo unless noted). Nothing here was re-run, and no value was
invented. Where a value is unknown, it says so (see "Gaps").

**Nothing in this recipe has been re-run.** Any regeneration is a post-hoc deviation (log it in
`prereg/PREREG_DEVIATIONS.md`). It is NOT a new locked test: the locked test ran once, `runs/20261118_204524_test` (from
`coverage_matched/ANALYSIS_PLAN_COVERAGE.md` section 1).

## 0. Code identity: verified frozen, not just near-freeze

- The code in `code/` comes from a mirror of the project on the GPU server, taken 2026-11-18 12:45 PT (20:45 UTC). The
  freeze happened at 2026-11-18T20:45:09Z (`prereg/TEST_PREREG.md` end of section 8).
- The 44-file `TEST_PREREG_SRC.sha256` manifest file was lost with the cloud GPU instance. **However, its full content is reproduced in
  section 8 of the frozen `prereg/TEST_PREREG.md`.**
  - That frozen copy has sha256 `247250104f3ee1230f9b2928cb649e65eceae425191c9bab43c714c37bfd6197`. It matches the hash
    recorded in `prereg/PREREG_DEVIATIONS.md` item 17 (taken from the GPU server `<paper_work>/v02/TEST_PREREG.md`).
  - The manifest is extracted to `prereg/TEST_PREREG_SRC.sha256.reconstructed`.
- `sha256sum -c` of those 44 entries against `code/` gives **44/44 OK** (`FROZEN_CODE_CHECK.txt`). Every `src/*.py`,
  `src/chain_test.sh`, `configs/test_*.yaml`, `configs/dev_sensitivity.yaml` and `configs/dev_ndt.yaml` is therefore
  byte-identical to the code used by the locked test.
- **Not covered by the manifest, so near-freeze only:**
  - `configs/sft_train.yaml`, `configs/run_lora_eval_v2.yaml` and the other dev configs;
  - `src/chain_lora_v2.sh`, `src/chain_after_crash.sh`, `src/launch_*.sh`;
  - `code/vllm_env.sh`;
  - `code/tests/`.
  These are the mirror copies from 2026-11-18 12:45 PT.
- `src/train_lora.py` and `src/chain_lora_v2.sh` are identical to the copies the LoRA v2 chain stored in its run dir
  (`run_records/runs/20261116_082056_lora_v2/`).
- `code/` also contains two pre-freeze leftovers: `src/run_scale.py.bak_pre_resume` and `legacy_backup_pre_summaryfix/`.
- `prereg/TEST_PREREG_pre_freeze_draft_mirror.md` is a pre-freeze draft (13,659 bytes, no section 8). Use
  `prereg/TEST_PREREG.md`.
- The older dev manifest `prereg/PREREG.sha256` (Nov 14) does not match the current `src/llm_claims.py` and `src/run.py`.
  Those changes predate the test freeze (PREREG_DEVIATIONS items 1-16), and the frozen manifest above is the authority.

## 1. Environment

Source: `logs/pip_install.log` ("Successfully installed" lines) and `run_records/.../adapter_config.json`.

- Python 3.12 (from the `cpython-312` bytecode names in the mirror). The exact patch version is unknown.
- Installed packages:

  | package | version |
  |---|---|
  | vllm | 0.33.0 |
  | torch | 2.14.0 |
  | transformers | 5.20.2 |
  | peft | 0.21.3 (also `peft_version` in adapter_config.json) |
  | accelerate | 1.15.0 |
  | huggingface_hub | 2.4.0 |
  | numpy | 2.3.5 |
  | pandas | 3.1.1 |
  | scipy | 1.18.1 |
  | scikit-learn | 1.9.1 |
  | pyarrow | 26.0.1 |

- **TRL was not used.** `src/train_lora.py` is a custom PyTorch + PEFT loop.
- The log shows no lock file or `pip freeze`, and the install order was vllm first, then accelerate and peft.
- Before any vLLM or torch.distributed job, source `code/vllm_env.sh`, which keeps every listener on loopback. Its PATH line
  points at the old cloud GPU venv, so edit that line.
- Third-party repos were cloned into `third_party/` (`logs/git.log`). The URL and commit were read with
  `git -C third_party/<repo> remote get-url origin` and `rev-parse HEAD` on the mirror, 2026-11-23:

  | repo | URL | commit |
  |---|---|---|
  | AnomLLM (synthetic generators; `src/run.py` imports `third_party/AnomLLM/src`) | https://github.com/Rose-STL-Lab/AnomLLM.git | `bf7827dfd63e5cd134f5b2412efc54175e5aee72` |
  | ESA-ADB (benchmark code) | https://github.com/kplabs-pl/ESA-ADB.git | `67194d389c4aa33a9a61fa0715ebdac3002b11b2` |

  These clones are still on the GPU server in the mirror's `third_party/`. They are not copied into this repo, because they
  are upstream code.

## 2. Data and splits (data itself is NOT in this repo)

Sources: `prereg/PREREG.md` "Data" and "Splits", `prereg/TEST_PREREG.md` section 1, `src/run.py`, `src/data.py` and
`src/prep_splits.py`.

- **ESA-ADB:** Zenodo concept DOI 10.5281/zenodo.12528695, record 15237121. Mission1 has 76 channels and Mission2 has
  100.
  - Expected layout: `data/esa_adb/ESA-Mission{1,2}/` containing `channels/<ch>.zip` (pickled pandas), `labels.csv` and
    `anomaly_types.csv` (`src/data.py`, `src/run.py` line 48).
  - Zip sha256s were in `data/esa_adb/SHA256SUMS`, which is **lost** (see Gaps).
- **OPSSAT-AD:** Zenodo 12588359, `data/opssat_ad/segments.csv`. It is excluded from the dev scale run and the test
  (PREREG_DEVIATIONS item 7) but is still used by `prep_splits.py`.
- **Splits:** `python src/prep_splits.py` gives a chronological cut, test_frac 0.30 and dev_frac 0.25, and OPSSAT uses
  by-rank. It writes `data/splits/*.{train,dev,test}.index.json` and `SPLITS.json`. Verify the output against these
  recorded hashes:

  | file | sha256 | source |
  |---|---|---|
  | mission1.test.index.json | `7e0ccf90e0359aa60d94609babb12be9bddb7f51c7cb4d724464dfd5c284e54d` | `prereg/TEST_PREREG.md` section 1 |
  | mission2.test.index.json | `8cf63f0be584eaf5d936f740b958af73715632ae71392cab024d8030490bbf49` | `prereg/TEST_PREREG.md` section 1 |
  | opssat test index | `a75e1f3674fa9109a4e0676444cef7f90f0a301efbd18a77012d7176329289ef` | `prereg/PREREG.md` |
  | mission1.train.index.json | `ca66265acf04f1078f298c7378270fa7aef6907ce065070ee3333b647090dcf6` | `run_records/runs/20261115_182258_lora/sft/sft_stats.json` guard |
  | mission2.train.index.json | `9bfea278a31e988414c6ed4082120e02c74765b2bc1bf7fd80530492208c34e3` | same |
  | opssat.train.index.json | `abb8e1b22301420fad212373c132e2a00662ff68813b0404c64413c26cdb4150` | same |

  Dev-index hashes are not recorded anywhere that survived.
- Cuts and counts (`prereg/PREREG.md`):

  | mission | cut_dev | cut_test | n train / dev / test |
  |---|---|---|---|
  | mission1 | 2007-05-13T13:00:40.7349 | 2009-10-12T16:50:28.8642 | 109 / 33 / 54 |
  | mission2 | 2001-11-01T01:48:45.552 | 2002-06-12T09:25:31.302 | 302 / 145 / 197 |

- Synthetic generator seeds (`prereg/TEST_PREREG.md` section 1, `configs/*.yaml`):
  - dev: 1000-1014
  - test: 3000-3014
  - LSTM training: 5000-5029
  - SFT: 7000-7014

## 3. Detectors

Sources: `prereg/TEST_PREREG.md` section 3, `src/detector.py`, `src/learned_detector.py`, `src/train_lstm.py`,
`src/train_lstm_ext.py` and `prereg/NDT_TUNE.md`.

- **oracle:** the gold intervals of the window channels.
- **robust_z:** thr 5.0, window 31, merge_gap 10, min_len 2, at most 3 intervals per channel (`detector:` block in every
  config).
- **lstm_telemanom** (faithful Telemanom NDT, item 16). Its LSTM bank (`models/lstm_telemanom_v2`) is **lost** and must be
  retrained.
  1. Bank v1: `python src/train_lstm.py` (`src/launch_item2_3.sh`). It fits a per-channel `ChannelLSTM(seq_len=64,
     hidden=64, layers=2)` with `fit(n_seq=4000, epochs=12, batch=512, lr=1e-3, seed=0)` on TRAIN telemetry only (t <
     cut_dev, train anomaly intervals masked), plus synthetic training series seeds 5000+ (`src/train_lstm.py` lines
     94-138). Logged at 0.087 H200-h (`run_records/H200_HOURS_mirror_to_nov16.log`).
  2. Bank v2: `python src/train_lstm_ext.py`. It keeps v1 unchanged and adds mission1 channel_1. Ten mission2 channels (4,
     5, 47, 50-55, 60) have no train data, so they get no model. Logged at 0.002 H200-h.
  3. NDT parameters are frozen in `src/learned_detector.py` `NDT_DEFAULTS`: smoothing_span 5, error_buffer 100, p 0.13,
     z_lo 2.5, z_hi 12.0, z_step 0.5, max_seq 5, max_anom_frac 0.5, min_len 2. They were chosen on DEV with
     `src/ndt_tune.py` (`prereg/NDT_TUNE.md`, dev interval F1 0.714).

## 4. LoRA v2 SFT data

> **Important: rebuilding the paper's SFT data (added 2026-11-23 after the November 23 retrain).**
> PREREG_DEVIATIONS item 16 (2026-11-18) reused the detector name `lstm_telemanom` for the faithful Telemanom NDT
> detector. The paper's SFT data was generated on 2026-11-15, when `lstm_telemanom` meant the static-threshold LSTM
> detector (now called `lstm_static`, scored with the v1 LSTM bank). So the frozen `src/sft_data.py` with
> `configs/sft_train.yaml`, run as written, does NOT rebuild the paper's data: it uses the NDT detector, and its LSTM
> prompts differ a lot (zero-observation share 0.330 instead of about 0.156). To rebuild the paper's data, run
> `python tools/sft_data_paper_detector.py --config configs/sft_train.yaml --out <dir>` from inside `code/` (the script is
> `code/tools/sft_data_paper_detector.py`). It builds the `lstm_telemanom`
> tables with `lstm_static` and the v1 bank, keeps the label, and changes no frozen file.
>
> | SFT data | items | prompts (train / val) | val events | sft_train.jsonl sha256 |
> |---|---|---|---|---|
> | original, paper (2026-11-15) | 462 | 5,251 (4,989 / 262) | 23 | `c9ea63aa568410131ad883695597a3859aa2a9cadfbc04f32893feae394ff0e3` |
> | rebuilt with `tools/sft_data_paper_detector.py` (2026-11-23, retrained LSTM bank) | 462 | 5,263 (5,001 / 262) | 23 | `bb207f407b10d443876ca800c9f9f92abe5b8029c39715481d5d00050d2fffd5` |
> | frozen `src/sft_data.py` as written (NDT detector; not the paper's data) | 462 | 5,229 (4,971 / 258) | 23 | `5053045ebaeb58380760e40cbb4d476ec16d5c9cf4301384e7b6cc0ee1aaa5c9` |
>
> The rebuilt data is not byte-identical to the original, because the LSTM bank has to be retrained and GPU training is
> not bit-deterministic. Oracle and robust-z prompts match the original exactly in count; only the LSTM-detector prompts
> differ, slightly. For the same reason, a DEV eval that compares with the paper's LoRA v2 DEV numbers uses `lstm_static`.


Sources: `code/configs/sft_train.yaml` and `run_records/runs/20261115_182258_lora/sft/sft_stats.json`.

- Original command (from `src/chain_after_crash.sh` step c1; see the note above, it does NOT rebuild the paper's data with today's frozen code):
  `python src/sft_data.py --config configs/sft_train.yaml --out runs/<ts>_lora/sft`.
- Config:
  - seed 11, split train, both ESA missions (n_events 1000 means all train events).
  - n_gold_max 5, n_distractors 4, pre 6h, post 1h, max_window 48h, rule 30s, tol_s 300.
  - Synthetic: kinds point/trend/range/freq, n_series 15, seed 7000, 6 sensors, 1000 samples, tol_s 10.
  - Detectors oracle, robust_z and lstm_telemanom; conditions table_cite with and without abstain.
  - perturbation REMOVE/CONTRADICT with strongest_directed; raw_points 40; val_frac 0.05; max_obs_claims 4;
    max_temporal_claims 1.
- Targets are built programmatically from GOLD labels plus the raw signal (`target_rule` in sft_stats.json).
- **Expected output, used to verify a regeneration:**
  - 462 items: mission2 302, mission1 109, syn_point 14, syn_trend 11, syn_range 12, syn_freq 14.
  - 5,251 prompts, split into 4,989 train and 262 val (23 val events).
  - `sft_train.jsonl` sha256 `c9ea63aa568410131ad883695597a3859aa2a9cadfbc04f32893feae394ff0e3` (`data_sha256` in both
    v2 `train_summary.json` files).
- Caveats:
  - The SFT data was generated 2026-11-15 by the v1 chain. `sft_data.py` is in the frozen manifest, but whether it
    changed between Nov 15 and Nov 18 is unknown, so the sha256 check is the test.
  - The detector-dependent prompts also need the retrained lstm bank. A byte-identical match therefore depends on
    reproducing v1 bank outputs, which is not guaranteed (see Gaps).

## 5. LoRA v2 training (adapters lost; recipe complete)

Sources: `run_records/runs/20261116_082056_lora_v2/lora_Qwen2.5-{3B,7B}-Instruct/train_summary.json` (args),
`adapter_config.json`, `chain_lora_v2.sh` and `src/train_lora.py`.

- Base models: `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`, downloaded with `huggingface_hub.snapshot_download`
  (`src/download_models.py`). **No revision was pinned** (see Gaps).
- Command (`chain_lora_v2.sh`), run 7B first and then 3B:
  ```
  python src/train_lora.py --data <sft>/sft_train.jsonl --val <sft>/sft_val.jsonl \
    --epochs 2 --lr 1e-4 --rank 16 --alpha 32 --max-len 6144 --tokens-per-batch 16384 --grad-accum 2 \
    --base models/Qwen2.5-<SZ>-Instruct --out runs/<ts>_lora_v2/lora_Qwen2.5-<SZ>-Instruct \
    --merged-out models/Qwen2.5-<SZ>-Instruct-lora-sft-v2 --tag "lora_v2_train Qwen2.5-<SZ>-Instruct"
  ```
  - Defaults recorded in `args`: dropout 0.05, warmup 0.03, seed 0, max_bad_steps 5, log_every 10, allow_cudnn_sdp false.
  - The chain first ran a 60-step 7B smoke with `--max-steps 60 --smoke`, and nothing was saved from it.
- LoRA config (`adapter_config.json`):
  - r 16, lora_alpha 32, lora_dropout 0.05, bias none, task CAUSAL_LM.
  - target_modules q/k/v/o/gate/up/down_proj; no DoRA or rsLoRA.
- Optimizer (`src/train_lora.py`):
  - AdamW, weight_decay 0, betas (0.9, 0.999), grad clip 1.0.
  - Linear warmup, then a cosine schedule.
  - bf16, SDPA attention with the cuDNN SDPA backend disabled. This was the v1 NaN fix (PREREG_DEVIATIONS item 13); the v1
    run diverged at about step 51.
- **Expected outcome:**

  | model | steps | val_loss (ep0 → ep1) | trainable params | train wall |
  |---|---|---|---|---|
  | 7B | 535 | 0.01880 → 0.01706 | 40,370,176 | 0.818 h |
  | 3B | 535 | 0.01970 → 0.01901 | 29,933,568 | 0.540 h |

  Both runs had 0 non-finite steps.
- The paper used **merged** models (`models/<base>-lora-sft-v2`, 4 and 2 safetensors shards). vLLM loads the merged
  directory by name.
- METHODS.md prints `r=None` for the LoRA. That is a `make_paper_pkg.py` display bug, and the real r is 16 (from
  `adapter_config.json`).

## 6. Prompts, decoding, scoring (locked-test protocol)

Sources: `prereg/TEST_PREREG.md` sections 2, 4, 5 and 7, `configs/test_*.yaml` and `src/chain_test.sh`.

- **Prompts:** `src/llm_claims.build_prompt(condition, abstain, table_md, raw_text, window_desc)` is byte-for-byte the dev
  prompt.
  - Conditions: free_text and table_cite, each with and without abstain.
  - Perturbations REMOVE and CONTRADICT apply to table_cite+abstain.
- **Decoding:**
  - vLLM offline, bf16, max_model_len 8192, gpu_mem 0.90 (0.92 for 32B).
  - n=8 samples, T=0.7, LLM seeds 0, 1 and 2.
  - max_tokens 1024; for Qwen3, 1536 with thinking disabled.
- **Window seeds:** the test windows use config seed 1 (`configs/test_windows.yaml`).
- **Sequence:** follow `src/chain_test.sh` / `prereg/TEST_PREREG.md` section 7:
  1. `test_guard.py --check`
  2. `build_windows.py --locked-test`
  3. `detector_eval_split.py`
  4. `run_scale.py` with `test_prompted.yaml` for 3B/7B
  5. `run_scale.py` with `test_lora.yaml` for both LoRA v2 models
  6. secondary prompted models
  7. `aggregate_seeds.py`, `test_verdict.py`, `ablations.py`

  **Caution:** `test_guard.py` and `build_windows.py --locked-test` refuse a second locked-test run, by design. A
  regeneration needs a clearly labelled post-hoc path, not a bypass of the guard. Decide on that before regenerating.
- **Scoring:** `run_scale.py` → `clustered_score.py` → `indep_score.py`, using the independent scorer (gold labels and raw
  signal only).
  - The metrics and the decision rule are in TEST_PREREG sections 4-5.
  - Bootstrap: B=2000, `numpy.default_rng(0)`.
  - Judge spot check: `Qwen/Qwen3-32B` at T=0, sample rng 20261119 (`src/judge.py`, `src/download_judge.py`).
- **Coverage-matched supplement:** `coverage_matched/coverage_matched_20261121.py` (post hoc, CPU) re-derives claims from
  `raw_*.jsonl`. It needs regenerated raw outputs, and its `ROOT` is hard-coded to the old cloud GPU path.

## 7. GPU-hour estimate (the GPU server H200)

From the logged H200 hours on cloud GPU H200s (`run_records/H200_HOURS_test_dispatch.txt` and
`run_records/H200_HOURS_mirror_to_nov16.log`). These are estimates; the GPU server's H200s should be similar but are not
measured.

| step | logged H200-h |
|---|---|
| LSTM bank v1 + v2 | 0.09 |
| LoRA v2 training, 7B + 3B (+ 60-step smoke, small) | 1.36 |
| Primary prompted test (3B 0.58, 7B 0.98) | 1.56 |
| LoRA v2 test (7B 0.66, 3B 0.39) | 1.04 |
| **Adapters plus primary test arms** | **≈ 4.0 H200-h** |
| Secondary prompted test (Qwen3-8B, Qwen2.5-14B, Qwen3-14B, Qwen2.5-32B) | ≈ 13.2 |
| Judge on test | 0.03 |
| **Full test dispatch incl. dev extras** (H200_HOURS.txt header) | 20.28 |

- SFT data, scoring and aggregation run on CPU.
- Model downloads (3B, 7B, plus 8B/14B/32B and the Qwen3-32B judge if needed) are not counted.

## 8. Gaps (be explicit about these)

1. **Base-model revisions were not pinned.** `snapshot_download` was called without `revision`, and no commit hashes
   survived. A re-download may fetch newer Qwen snapshots.
2. **Data checksums were lost.** `data/esa_adb/SHA256SUMS` and the actual zips are gone. The ESA-ADB license is not stated
   in any surviving file; Zenodo record 15237121 has to be checked directly. The data download command is not in `src/`:
   `logs/download.log` only says `DL_DONE`.
3. **The LSTM bank weights are lost.** `train_lstm.py` seeds with 0, but GPU nondeterminism means retrained weights, and
   so the lstm_telemanom intervals, SFT prompts and lstm results, may not be byte-identical.
4. **The SFT data, adapters and merged models are lost.** Regeneration is verifiable only through `sft_train.jsonl`
   sha256 and the train_summary numbers above. A bit-exact adapter is not expected, because GPU training is
   nondeterministic.
5. **The locked-test raw outputs are lost** (`runs/20261118_204524_test`, which held raw_*.jsonl, indep_sum_*.json and the
   windows). The published numbers survive only as tables (`results/`). A regenerated run cannot be byte-compared with
   the original. It can only be compared at the table level, within sampling noise.
6. **The environment is not locked.** There is no `pip freeze`; only the top-level versions above are known. The Python
   patch version and the CUDA/driver versions are unknown.
7. **Some files are not in the frozen manifest:** `configs/sft_train.yaml`, `configs/run_lora_eval_v2.yaml`,
   `src/chain_lora_v2.sh` and `vllm_env.sh` are near-freeze mirror copies (2026-11-18 12:45 PT). The `sft_train.yaml`
   copy matches the config echoed into `sft_stats.json`. `chain_lora_v2.sh` matches the copy stored in the v2 run dir.
8. **Dev split index hashes** are not recorded in any surviving file.
9. **Two files were lost but their content survives:** `TEST_PREREG.sha256` and `TEST_PREREG_SRC.sha256` are gone as
   files, and their content is reconstructed from the frozen prereg (`prereg/*.reconstructed`).
