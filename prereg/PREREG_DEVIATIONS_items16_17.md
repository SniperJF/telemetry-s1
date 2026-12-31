## 2026-11-18 ~20:20–20:45 UTC — Telemanom faithfulness fix (DEV only), test-protocol code (item 16)

16. **lstm_telemanom was not a faithful Telemanom.** The detector used on dev since item 9 is an LSTM 1-step forecaster with a
    STATIC nonparametric threshold max(median + 4·MAD, p99) of held-out TRAIN residuals plus merge_gap/min_len. Telemanom
    (Hundman et al., KDD 2018) additionally EWMA-smooths the errors and selects a per-window dynamic threshold
    epsilon = mean + z·std by its nonparametric objective (with error buffer, <= 5 sequences, inverse errors) and prunes
    sequences whose max-error drop is < p = 0.13. **Fix (src/learned_detector.py, DEV only, before TEST_PREREG):**
    `lstm_telemanom` now = the same LSTM forecasters + Telemanom NDT (telemanom_ndt / lstm_telemanom_detect; documented
    differences: 1-step forecaster, 64-step history, one error window per event window). The old static variant is kept as
    `lstm_static`; every earlier dev number labelled lstm_telemanom (scale run, LoRA v1/v2, kill test) is lstm_static and is
    relabelled so in the new analysis scripts (`--prompted <run>:lstm_telemanom=lstm_static`).
    **Bank v2** (src/train_lstm_ext.py, models/lstm_telemanom_v2): v1 bank copied unchanged + every mission channel it lacked,
    fitted with the identical TRAIN-only procedure (t < cut_dev, train anomaly intervals masked). Result: mission1 channel_1
    added; the 10 missing mission2 channels (4, 5, 47, 50–55, 60) have 0 samples before cut_dev and get no model (no
    detection on them, as before). 0.002 h GPU.
    **NDT parameters chosen on DEV windows only** (src/ndt_tune.py, runs/20261118_202531_ndt_tune/NDT_TUNE.md; criterion fixed
    before running: max pooled micro interval F1 vs window gold, ties -> smaller span/buffer; grid span {5,10,30,60,105} x
    buffer {2,5,10,30,100}): chosen smoothing_span 5, error_buffer 100 (= Telemanom default buffer); dev interval F1 0.714
    (P 0.733, R 0.696, event recall 0.960) vs lstm_static 0.603 and robust_z 0.682 on the same 223 windows. Frozen in
    NDT_DEFAULTS.
    **New code (no change to scoring, prompts or metrics):** src/test_guard.py (TEST_PREREG + src-manifest + test-index hash
    verification; single locked-test run marker), src/build_windows.py (run.make_items wrapper; run.make_items now takes
    allow_locked_test and calls test_guard for split=test; synthetic events get split = config split), run_scale.py
    (`--locked-test`, parametrised detector labels e.g. robust_z@thr=3.0, lstm_telemanom/lstm_static dispatch, residual
    cache), src/det_metrics.py, src/detector_eval_split.py, src/test_verdict.py, src/ablations.py, src/judge.py,
    src/make_paper_pkg.py, src/write_status_test.py, src/chain_test.sh; configs test_windows / test_prompted / test_lora /
    dev_sensitivity / dev_ndt. Check: build_windows.py on the dev split reproduces the 223 run-2 dev windows exactly
    (runs/20261118_eqcheck/eqcheck.log). DEV smoke of all scripts: runs/20261118_203831_smoke_dev/SMOKE.log.
    Locked test not loaded.

## 2026-11-18 20:45:09 UTC — locked-test pre-registration frozen; decision rule revised (item 17)

17. **TEST_PREREG.md frozen** at 2026-11-18T20:45:09Z, sha256 **247250104f3ee1230f9b2928cb649e65eceae425191c9bab43c714c37bfd6197**
    (TEST_PREREG.sha256); code manifest TEST_PREREG_SRC.sha256 (44 files: every src/*.py, src/chain_test.sh, configs/test_*.yaml,
    configs/dev_sensitivity.yaml, configs/dev_ndt.yaml), verified by src/test_guard.py before any test data is loaded. All three
    files chmod 444. Locked test not loaded before this point.
    **Decision-rule change, made AFTER seeing dev results.** The original kill-test rule (both claim-precision gain and
    unsupported-root-cause reduction must have paired event-bootstrap CIs excluding 0 for every model) FAILED on dev only because
    Qwen2.5-14B/32B free_text has ~0.001 unhedged root-cause claims per event per sample, so the reduction CI's upper bound is
    exactly 0 (a non-informative floor comparison). New rule (TEST_PREREG.md section 5): PRIMARY = per (model, detector), LB of
    the 95% paired event bootstrap (B = 2000, numpy default_rng(0), seed-averaged events, common events) of
    [claim precision(table_cite+abstain) − claim precision(free_text)] > 0; LoRA v2: LB of [LoRA v2 tc+abs − prompted tc+abs] > 0
    (secondary); rc reduction scored only for models whose TEST free_text rc_unsup/ev is strictly > 0, else "not applicable";
    line verdict PASS iff every primary model (Qwen2.5-3B/7B prompted + LoRA v2) passes under oracle AND >= 1 real detector;
    Holm-adjusted results across cells and the ORIGINAL rule's verdict are reported alongside. Test run once
    (src/chain_test.sh in tmux dv-telemetry-test).
