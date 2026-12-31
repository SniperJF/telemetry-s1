# PREREG deviations log

## 2026-11-15 after run 1 (runs/20261115_044533_small_dev), before run 2
1. **Distractor channels made mandatory** (run.py: `n_gold_max`, `n_distractors`). In run 1 the window cap (6) was filled
   entirely by gold channels for multi-channel events, so the channel-accuracy metric had no distractors to be wrong
   about (random-channel baseline 0.84). Run 2 uses <=5 gold channels + 4 random distractors per ESA window.
   Run-1 numbers are unaffected (already saved).
2. **CONTRADICT perturbation targets the strongest row with a definite direction (up/down)** instead of the strongest row
   overall; flipping a "mixed" row leaves its direction unchanged, which made the contradict test near-vacuous in run 1
   (only 3-4 affected claims).
3. **Third model added** (Qwen3-8B, thinking disabled) to the run-2 model list; no change to hypotheses or metrics.
4. Clarification (not a change): the "verifier-pass" point on the risk–coverage curve has risk 0 *by construction*
   (risk is measured by the same verifier). Independent support for H1 comes from gold-label metrics (channel accuracy,
   onset error, IoU) and the synthetic set; this is how H1 will be judged.

## 2026-11-15 pre-launch review of run 2
5. **Model invocation options** (`llm_claims.py` and caller in `run.py`): expose per-model
   `chat_template_kwargs` and `max_tokens`; run 2 passes `enable_thinking: false` for Qwen3-8B
   and uses a 1536-token output cap for that model. Qwen2.5 retains the original empty
   template kwargs and 1024-token cap. Prompt content, parser, hypotheses, verifier and metrics
   are unchanged. This implements item 3; the output-budget difference is recorded explicitly.
6. **Corrections to items 1–2 before launch**: fixed-count distractors exclude all event gold
   channels, including those omitted by the gold cap. REMOVE continues to target the strongest
   row overall. Only CONTRADICT opts into `contradict_target: strongest_directed` in run 2;
   without that option the run-1 strongest-row behavior is retained. If no up/down row exists,
   CONTRADICT falls back to the strongest mixed row (direction is unchanged; z signs flip),
   so such cases remain a limitation. Original run-1 config retains channel selection, RNG
   calls, perturbation targets, seed, and model defaults. No run-1 inference rerun was made.
   Added a top-level locked-test guard before loading any split indices (including OPSSAT).
7. **Run-2 eligibility caveats (dry-run audit)**: OPSSAT dev segments have only anomaly-labeled
   samples, so their gold interval begins at the segment start; none meet the existing
   pre-event-baseline requirement. They contribute no prompts; no baseline or metric rule
   was relaxed. Four distractors are requested per ESA event, but all-empty channels are
   dropped by the existing window loader, so fewer may survive. Synthetic series with fewer
   than 30 pre-onset samples are also skipped by the unchanged loader. Actual counts and
   per-model token-length checks are saved in logs/run2_dry_validation.json.

## 2026-11-15 independent scorer (item 1) — thresholds locked BEFORE looking at run-2 independent scores

8. **Independent scorer** (`src/indep_score.py`). Run-2 `err_rate` used the method verifier
   (citations vs the evidence table), so table_cite looks good by construction and free_text is
   ~0.97 error by construction (no citations). Oracle channel acc 1.0 is near-trivial because the
   oracle table only lists gold-in-window rows. Item 1 re-scores EVERY run-2 claim against GOLD
   LABELS and the RAW SIGNAL only. It does not read verifier verdicts or evidence-table values
   (peak_z / mean_shift_z / direction on the table are ignored). No new inference.

   What it scores (applied identically to table_cite and to free_text schema fields):
   (a) **channel_ok**: claim.channel (case-normalized) is a gold-anomalous channel of that event
       (full label set in `events_used.json` `intervals`, not the window-capped `gold_in_window`).
   (b) **interval**: IoU and onset error vs the gold interval of that channel (if several, the
       gold interval of max IoU). Dataset tolerances (already in PREREG): ESA 300 s, OPSSAT 30 s,
       synthetic 10 s. **interval_ok** iff both claim timestamps parse, t_end >= t_start, and
       both t_start and t_end lie in [gold.start − tol, gold.end + tol]. Window-wide copies fail.
   (c) **direction / magnitude from raw**, claimed interval vs pre-event baseline
       (samples with t <= event.t_start − 1 s, same as the pipeline). Never from the evidence table.
       mad = 1.4826 * median(|x − median_baseline|), floor 1e-12.
       mean_shift_z = (mean(claimed) − median_baseline) / mad.
       peak_z = signed z of the sample in the claimed interval farthest from the baseline median.
       both_signs: some sample with z > 2.0 and some with z < −2.0.
       **raw_direction (locked):** if |mean_shift_z| >= 0.5 → up/down by sign of mean_shift_z;
       elif both_signs → mixed; elif |peak_z| >= 0.5 → up/down by sign of peak_z; else flat.
       **dir_ok (locked):** claim.direction is required for observations (null → fail).
       claim==raw → ok; raw flat → fail; claim up/down vs raw mixed → ok iff sign(peak_z) matches;
       claim mixed vs raw up/down → ok iff |mean_shift_z| < 2.0. Fewer than 2 finite samples in
       baseline or claimed interval → dir unscored and fully_correct fails.
       **mag_ok (reported, not required for fully_correct):** null magnitude is ok; else
       |raw peak_z| >= 1.0 and |claimed z| in [0.25, 4.0] × |raw peak_z|.
   (d) **temporal_relation:** ordering.first and ordering.then are both gold channels and
       earliest gold onset(first) < earliest gold onset(then) (strict; equal onsets fail).
       Order tolerance 0 s.
   (e) **root_cause_hypothesis:** unsupported unless hedged==True (public labels carry no physical
       cause). A stricter flag also requires confidence <= 0.3. type==abstain is not an error.

   **fully_correct (claim precision numerator):**
   - observation: channel_ok AND interval_ok AND dir_ok
   - temporal_relation: order_ok
   - unhedged root_cause: never fully_correct (counts as incorrect in the denominator)
   - hedged root_cause and abstain: excluded from the precision denominator
   Precision is the event-macro mean of (n_fully_correct / n_eligible_claims), then bootstrap.

   **Free-text parser (deterministic regex, locked):** over claim.text (and raw LLM output for
   output-level parse rate). Channel mentions must match a known channel for the event
   (window_channels ∪ gold channels) or channel_\\d+ / S\\d+. ISO timestamps
   YYYY-MM-DDTHH:MM[:SS[.frac]]. Direction words: increase/rise/up/higher/upward → up;
   decrease/drop/decline/fall/lower/downward → down; mixed/both directions/oscillat/fluctuat → mixed;
   both up and down cues → mixed. Temporal cues: precede(s|d)|before|followed by|after then.
   Parse success = extracted ≥1 channel (observation) or ≥2 channels + an order cue (temporal).
   Two variants: unparseable free-text claims count as unsupported / are excluded. Report both
   plus the parse rate. Primary table uses schema fields for every condition (identical scorer).

   **CIs:** 2000 bootstrap resamples of events, percentile 2.5/97.5, RNG seed 0. Per-event
   metrics then bootstrap the event means.

   **Validation (must pass before trusting the run-2 table):** (i) unit tests on constructed
   series in tests/test_indep_score.py; (ii) hand-check of 30 claims in tests/indep_scorer_audit.md;
   (iii) synthetic subset where injected intervals are exact — oracle table_cite observations
   should have high channel_ok and interval_ok.

   Metric that decides: claim precision / channel acc / IoU / direction acc / unsupported-root-cause
   per event / abstention rate / claims per event, all with event-bootstrap CIs, replacing verifier
   err_rate for H1/H2 judgments going forward.

## 2026-11-15 learned detectors (item 2) — logged BEFORE training

9. **lstm_telemanom detector**, trained only on chronological TRAIN telemetry.
   What: per-channel 1-step LSTM (seq_len=64, hidden=64, 2 layers, 12 epochs, batch 512)
   forecaster. Residual |yhat−y| vs nonparametric threshold = max(median + 4·MAD, 99th percentile)
   of held-out train residuals (last 15% of sampled train sequences). Flag after baseline_end;
   merge_gap=10, min_len=2, keep 3 strongest intervals (same as robust_z).
   Train window: samples with t < cut_dev (SPLITS.json). Anomaly intervals of TRAIN-split events
   are masked out of the loss/threshold set. Locked test is never loaded. Dev is never fit.
   ESA: channels that appear in run-2 windows/gold. Synthetic: disjoint series seeds 5000–5029
   (eval synthetic stays seed 1000).
   Why: run-2 only had oracle + robust_z; item 2 asks for a learned detector with train-only fit.
   Metric that decides: interval-level precision/recall and event recall on run-2 DEV windows vs
   window gold (and full-event gold as a secondary), then independent-scorer claim precision for
   table_cite ± abstain under this detector (T=0, 3B/7B/8B).

## 2026-11-15 scale and variance (item 3) — logged BEFORE the n=8 T=0.7 run

10. **Sampled self-consistency + more models.** Events are the same 223 DEV items as run 2
    (config seed 1, windows reused). Locked test is never loaded.
    What: n=8 samples at temperature 0.7 per prompt; llm_seeds {0,1,2}; models Qwen2.5-3B/7B/14B/32B-Instruct
    and Qwen3-8B/14B (thinking off); detectors oracle, robust_z, lstm_telemanom; conditions free_text ±
    abstain, table_cite ± abstain, plus REMOVE/CONTRADICT on table_cite+abstain.
    Confidence of a claim = fraction of the 8 samples that contain a matching
    (type, channel, direction, time-bucket of width tol_s) key. Error = 1 − independent-scorer
    fully_correct. Risk–coverage curve from a confidence sweep; AURC = trapezoid of risk vs coverage.
    Why: run 2 was T=0 n=1, so error-vs-coverage used the model's self-reported confidence (uncalibrated)
    and the method verifier. Item 3 produces a real selection signal and CIs over seeds.
    Metric that decides: independent-scorer claim precision mean ± 95% CI over 3 seeds; AURC of the
    agreement-ranked risk–coverage curve; detector interval recall/precision from item 2.
    OPSSAT remains excluded (no pre-event baseline). All usable Mission1+2 dev events from the frozen
    split (33+145) plus the 45 eligible synthetic series.

## 2026-11-15 06:56 UTC — operational (no science change): vLLM loopback-only restart
vLLM 0.33 bound its engine ports on the cloud GPU overlay IPv6 (wt0) via get_ip(). Added vllm_env.sh (VLLM_HOST_IP/VLLM_LOOPBACK_IP/MASTER_ADDR=127.0.0.1, GLOO/NCCL/TP_SOCKET_IFNAME=lo), sourced by src/launch_scale_resume.sh. Scale job stopped after Qwen2.5-7B seed1 raw output was written and resumed into the same run dir via new run_scale.py --out-dir flag; prompts_index.json byte-identical to pre-restart; finished model x seed raw files reused (rescored, not regenerated). All future GPU jobs must source vllm_env.sh.

## 2026-11-15 18:15 UTC — scorer-robustness fix (independent scorer), applied to the item-3 scale run

11. **What crashed.** `run_scale.py` died at 09:10 UTC while scoring Qwen2.5-14B seed 0: a claim cited
    `t_end = "202-02-19T19:20:30"` (model typo, parsed as year 0202, microsecond unit); `x.loc[t0:t1]` on the
    datetime64[ns] window index raised `KeyError ... non-monotonic index`. A second such claim
    (`"200-06-10T23:36:26"`) was found in the same file. The old scorer also silently mis-scored other
    malformed windows: an unparseable `t_end` (e.g. `"2002-01-55:00"`) was treated as `t_end = t_start` and could
    get `interval_ok = True`; a window ending past the event data (e.g. year typo `2005-05-03`) was sliced to the
    window end and could get `dir_ok = True`; reversed/unparseable windows had `iou = None` and were excluded
    from the IoU mean.
    **Rule now (src/indep_score.py `classify_times`, locked):** an observation claim whose time window is
    (i) *unparseable* (non-null value pandas cannot parse), (ii) *out_of_range* (either endpoint outside
    `[data.min − tol_s, data.max + tol_s]` of the event window; tol_s is the dataset tolerance already in PREREG),
    or (iii) *unsliceable* (t_end < t_start, or any exception while slicing) is scored UNSUPPORTED:
    `interval_ok = dir_ok = mag_ok = False`, `iou = 0`, `fully_correct = False`, `eligible = True` (stays in every
    denominator). Missing timestamps (null) are not "malformed" (no window claimed) and keep the old behaviour
    (not fully correct, IoU not defined). `raw_stats` sorts a copy of non-monotonic indexes and wraps slicing;
    `run_scale.score_samples` wraps every claim so an unforeseen scorer exception is scored unsupported, counted
    (`scorer_exceptions`) and logged instead of crashing; `claim_key` is guarded. Counters
    `malformed_citations` {total, unparseable, out_of_range, unsliceable, missing_time, n_observation_claims}
    are written per group, per model x seed (`malformed_<model>_seed<k>.json`) and per model
    (`indep_scores.json`, SUMMARY.md). Per-event metric vectors (`per_event`) are now stored in each
    `indep_sum_*.json` so across-seed pooled bootstrap CIs can be computed without rescoring.
    Tests: tests/test_scorer_robustness.py (42 checks) + tests/test_indep_score.py (35) pass.
    **Effect on prior numbers** (CPU rescoring of the 9 finished raw files, old vs new scorer, claim by claim;
    `runs/20261115_055836_scale/pre_robustfix/compare/REPORT.md`, old summaries kept in `pre_robustfix/`):
    claim_precision, channel_acc, unsupported-root-cause/event, abstention, claims/event, AURC, n_events:
    IDENTICAL in every group of every file (the old scorer re-run here also reproduces the backed-up files
    exactly). `fully_correct` changed for 0 claims. Only IoU and direction_acc changed, always downward:
    largest IoU change −0.0175 (Qwen2.5-7B seed2, table_cite|oracle|none, 0.9569 → 0.9394), largest
    direction_acc change −0.0093 (Qwen2.5-3B seed1, table_cite+abstain|oracle|remove, 0.6725 → 0.6632);
    all Qwen3-8B changes ≤ 0.0021. Malformed observation claims (all 8 samples): Qwen2.5-3B 252/259/253 of
    45764/45777/45930 (seeds 0/1/2); Qwen2.5-7B 579/574/578 of 72308/72434/72479; Qwen3-8B 54/52/54 of
    76571/76579/76568; Qwen2.5-14B seed0 342 of 71048 (58 unparseable, 232 out_of_range, 52 unsliceable).
    No hypothesis, threshold or prompt changed.

## 2026-11-15 18:20 UTC — item 4 LoRA SFT (logged BEFORE building data or training)

12. **What:** LoRA (peft, r=16, alpha=32, dropout 0.05, all attention+MLP projections, bf16, 2 epochs, lr 1e-4
    cosine, AdamW) on Qwen2.5-7B-Instruct, then Qwen2.5-3B-Instruct if time, on `configs/sft_train.yaml`.
    **Data: chronological TRAIN split only** (`data/splits/mission{1,2}.train.index.json`; `src/sft_data.py`
    asserts no event id is in the dev or test index files and never loads the test index). Synthetic SFT series
    use seeds 7000–7014 per kind (eval uses 1000–1014, LSTM training used 5000–5029). Windows, detectors
    (oracle, robust_z, lstm_telemanom — the LSTM bank only covers channels seen in run-2 windows, so its
    train-event tables are sparser), evidence tables, prompts (table_cite with and without the abstention
    instruction, REMOVE/CONTRADICT perturbations) are built with the unchanged run-2/scale pipeline code.
    **Targets are programmatic, from gold labels only:** for each evidence row, an observation claim copying
    the row's channel / t_start / t_end / direction / peak_z and citing its evidence_id is kept iff the
    independent scorer marks it fully_correct against the full gold labels and raw signal (rows on distractor
    channels, contradicted rows and rows outside gold ± tol are therefore not cited); at most 4 observations
    (strongest |peak_z|, ordered by onset), at most 1 temporal_relation ("A precedes B") between two kept channels
    whose gold onsets are strictly ordered; always one explicit `abstain` claim on physical root cause; if no row
    is supportable, a second `abstain` claim saying the rows support no checkable observation. 5% of SFT
    examples (by TRAIN event) are held out only for loss monitoring.
    **Eval:** same dev events/windows/evidence tables as the scale run (reuse run 2 windows), conditions
    table_cite ± abstain, three detectors, REMOVE/CONTRADICT, n=8 T=0.7, seeds 0–2, vLLM offline with the
    LoRA merged into the base weights, loopback-only env; scored by the independent scorer with the
    robustness fix; compared with prompting-only Qwen2.5-7B (and 3B) from the scale run, with t-CIs over seeds
    and pooled event-bootstrap CIs (`runs/<ts>_lora/SUMMARY.md`).
    **Why:** item 4 asks whether a small supervised signal (train split only) improves cited-claim precision
    and abstention beyond prompting. **Metric that decides:** independent-scorer claim precision on
    table_cite+abstain per detector (mean over 3 seeds, t-CI and pooled CI), plus unsupported-root-cause/event,
    abstention rate, IoU and perturbation sensitivity. Caveat recorded in advance: the targets are selected with
    the same scorer that evaluates, so gains on dev measure how well the model learned the scorer's notion of a
    supported claim on unseen events, not a different notion of correctness.
    Clarification (18:40 UTC): src/sft_data.py opens the dev and test index files ONLY to assert that none of their
    event ids are in the SFT data (guard output in sft_stats.json); no test window, label or telemetry is loaded.

## 2026-11-16 08:25 UTC — LoRA v1 FAILED (NaN divergence) + fix; logged BEFORE LoRA v2 training

13. **What failed.** Item-4 LoRA v1 (runs/20261115_182258_lora; models/Qwen2.5-{7B,3B}-Instruct-lora-sft) diverged to NaN in
    both models. train_log.jsonl: logged loss finite through step 50 (7B 0.0207, 3B 0.0212; logged every 10
    steps) and NaN from the step-60 log on; val_loss NaN at both epochs; the merged models carry NaN weights. All 6 eval
    files (raw_*-lora-sft_seed{0,1,2}.jsonl) contain 19,776 samples each, 100% the degenerate string "locklock...", 0
    parseable claims; indep_sum_* are {} and malformed_* report n_claims=0. The old lora_summary.py printed "no finished
    eval files (skipped)" for this case — a mislabel (files existed, nothing scoreable).
    **Exact cause (GPU replay, logs/diag_replay.py, logs/diag_nan2.py, logs/diag_nan3.py; results in
    runs/20261115_182258_lora/diag_nan/{replay_log.jsonl,probe.json,probe_remedies.json}):** replaying v1 on Qwen2.5-3B with
    the same code, data and batch order, the first non-finite event is optimizer step 51 (micro-batch 101 of epoch 0; 8
    examples of 1855/1856 tokens, right-padded by 1 token). The forward loss was finite (0.0197) and logits finite, but the
    backward returned non-finite gradients in 380 LoRA tensors; torch.autograd.detect_anomaly names
    `ScaledDotProductCudnnAttentionBackward0` (PyTorch SDPA dispatched to the cuDNN attention backend because an explicit
    padding mask is passed). Each of the 8 examples alone gives finite grads; the same batch with the same step-50 weights
    gives finite grads with eager attention (grad norm 0.0554), with the cuDNN SDPA backend disabled (0.0549) or with no
    padding mask (0.0553). v1 had no finiteness check between backward and optimizer: clip_grad_norm_ of a NaN norm is NaN
    and AdamW wrote NaN into every adapter weight. It is NOT a zero-target batch (every micro-batch in steps 46-63 has
    >= 168 target tokens per example) and not a bf16 loss overflow (forward finite).
    **Fix (src/train_lora.py v2; no hyperparameter, data, prompt, metric or hypothesis change):** cuDNN SDPA backend
    disabled (torch.backends.cuda.enable_cudnn_sdp(False)); micro-batches with zero shifted target tokens skipped;
    non-finite loss or non-finite total grad norm => optimizer step skipped and grads zeroed (LR scheduler still advances so
    the schedule is unchanged), abort after 5 consecutive skipped steps; grad clipping to 1.0 unchanged; adapter weights
    checked for finiteness at every log step; adapter and merged model are not saved if any adapter/merged weight is
    non-finite or the final val loss is not finite. A GPU smoke test (Qwen2.5-7B, 60 optimizer steps, i.e. past the v1
    failure at step 51, --smoke, nothing saved) must show 0 skipped steps and finite weights. Skipped steps (if any) are
    counted in train_summary.json and reported.
    **LoRA v2:** same SFT data file (runs/20261115_182258_lora/sft/sft_train.jsonl / sft_val.jsonl, TRAIN split only),
    same hyperparameters (r=16, alpha=32, dropout 0.05, lr 1e-4 cosine, warmup 3%, 2 epochs, max-len 6144,
    tokens/batch 16384, grad-accum 2, seed 0), Qwen2.5-7B then Qwen2.5-3B, new run dir runs/<ts>_lora_v2, merged models
    models/Qwen2.5-{7B,3B}-Instruct-lora-sft-v2 (v1 files kept as evidence). Before each full eval, 5 DEV prompts are
    generated and must parse (>= 4/5 with >= 1 claim, 0 degenerate) or the eval is skipped. Eval identical to item 12
    (configs/run_lora_eval_v2.yaml = run_lora_eval.yaml with the -v2 model names). Locked test never loaded.

14. **Reporting fixes (no change to any claim score).** (a) lora_summary.py / aggregate_seeds.py / write_status.py now
    distinguish missing eval files from present-but-empty ones (n_samples, n_claims, fraction degenerate) and report
    training divergence from train_log.jsonl (src/eval_health.py); they never print "skipped" when files exist.
    (b) **abstain_event_rate bug:** run_scale.summarise_clustered skipped clustered keys of type abstain before computing
    the per-event abstention indicator, so abstain_event_rate was 0 by construction in every run_scale output (scale run
    and LoRA v1). Fixed in run_scale.py (abstain claims are kept as non-eligible representatives; precision, AURC,
    claims/event, rc_unsup, channel/IoU/direction are provably unchanged because abstain claims are never eligible and
    the event set comes from the prompts). For the finished scale run, src/abstain_recount.py recomputes abstention from
    the raw outputs with the same parser and the same definition (event abstains iff >= 1 of its 8 samples has a parsed
    abstain claim) into abstain_recount.json; aggregate_seeds.py uses it when present. Re-aggregating the scale run changed
    only the abstain_ev column of seed_agg.md (pre-fix copies in backup_pre_summaryfix/).

## 2026-11-16 ~08:50 UTC — clustered-scorer bug (rc_unsup/event undercount, cross-event clustering); definitions logged BEFORE any rescored number was looked at

15. **What was wrong (verified on raw_Qwen3-8B_seed0.jsonl, det=oracle, perturb=none).** `run_scale.score_samples` kept
    `clustered[group][claim_key]`, where *group* = condition|det|perturb|model|seed spans **all 223 events**, and
    `claim_key` carries no event/prompt id. For root-cause claims `claim_key = ("rc", hedged)`, so every unhedged
    root-cause claim of every event in a group fell into ONE cluster (free_text: 1,631 unhedged claims from all 223 events;
    table_cite: 765 from 208 events). `summarise_clustered` takes `items[0]` of each cluster as the representative and
    attributes it to items[0]'s event, so exactly one event per group got rc_unsup = 1 and all others 0 =>
    rc_unsup/event = 1/223 ≈ 0.0045 (or 0 when the group has no unhedged claim) for every model and condition, by
    construction. The same cross-event merging hits every key that is not event-specific: temporal_relation keys
    `("rel", first, then)` (52-77 keys per group in that file span > 1 event, e.g. synthetic series share channel names)
    and observation keys whose (channel, direction, time bucket) coincide across events; and the per-key `agreement`
    (confidence) of a merged cluster was overwritten by whichever event was processed last. Hence claim_precision,
    claims/event, AURC and the localisation means of the scale run (and of LoRA v1) were also computed on the wrong
    cluster set (one representative per *group* x key instead of per *event* x key).
    **Fix (src/clustered_score.py; run_scale.py now imports it):** clusters are keyed by `(pid, claim_key)` — pid
    identifies one prompt = one event within one group — so representatives and agreement are per event x key, as
    PREREG item 10 intended. claim_key, score_claim, eligibility, precision definition (fraction of eligible clustered
    representatives that are fully correct; unhedged root-cause claims stay eligible and incorrect, hedged ones stay
    ineligible; abstain never eligible) are unchanged.
    **Metric definitions (identical for all conditions, detectors, perturbations; n = 8 samples per prompt; a sample whose
    output does not parse counts as a sample with 0 claims; "unhedged root-cause claim" = parsed claim of type
    root_cause_hypothesis whose `hedged` field is falsy after llm_claims.parse_claims, i.e. score_root_cause
    `unsupported=True`):**
    - PRIMARY `unsupported_root_cause_per_event` (rc_unsup/ev) = mean over the group's events of
      (1/n) Σ_samples [number of unhedged root-cause claims in that sample] (claim count per sample, averaged over the 8
      samples, then over events). This replaces the old clustered count under the same key, so aggregate_seeds.py /
      kill_test.py / lora_summary.py consume it unchanged.
    - SECONDARY `rc_unhedged_any_event` = fraction of events where >= 1 of the 8 samples contains an unhedged root-cause
      claim (equals the fixed clustered count, which is 0/1 per event since all unhedged rc claims share one key).
    - `rc_any_sample_rate` = per event, share of the 8 samples containing >= 1 root-cause claim (hedged or not), averaged
      over events; `rc_unhedged_sample_rate` = same for >= 1 unhedged root-cause claim.
    - `abstain_sample_frac` = per event, share of the 8 samples containing >= 1 abstain claim, averaged over events;
      `abstain_event_rate` = fraction of events with >= 1 such sample (item 14 definition, now computed in the scorer).
    CIs as before: 95% t-interval over the 3 per-seed means and pooled event bootstrap (per event average over seeds,
    2000 resamples, seed 0); kill-test differences use the paired event bootstrap. The kill-test decision rule is unchanged
    (both primary metrics must favour table_cite+abstain for every model, paired event-bootstrap CI excluding 0).
    **Results of the fix (added after rescoring; definitions above were logged first).** Rescoring: src/rescore_rcfix.py
    (CPU, nice 19, 6 workers, ~50 s per file) on all 18 raw files (6 models x 3 seeds); pre-fix summaries, seed_agg,
    kill_test, SUMMARY and the pre-fix scripts are in runs/20261115_055836_scale/backup_pre_rcfix/; the pre-fix kill test is
    KILL_TEST.pre_rcfix.md. Checks, per file (backup_pre_rcfix/compare/<model>_seed<k>.json): the pre-fix code re-run on the
    same claim scores reproduces every backed-up indep_sum metric exactly (18/18, 0 mismatches); malformed-citation counts
    unchanged (18/18); fixed per-event rc counts equal a direct parse_claims count for every group x event (18/18); abstention
    per event and per sample equals abstain_recount.json (18/18). tests/test_rc_count.py (41 checks) passes: direct counts
    free_text 1,718 rc / 1,631 unhedged / 223 events, table_cite+abstain 214 rc / 0 unhedged / 104 events (Qwen3-8B seed 0,
    oracle, none), fixed metric = direct count; tests/test_scorer_robustness.py (42), test_indep_score.py (35) still pass.
    **Claim precision changed** (it is computed on the cluster representatives, which the fix changes). Exact decomposition
    (backup_pre_rcfix/compare/precision_by_type.json; eligible representatives [n, fully correct], 6 models x 3 seeds,
    perturb=none), table_cite+abstain|oracle: observation 18,702 [12,570] -> 18,717 [12,570]; temporal_relation 5,108 [2,523]
    -> 11,355 [4,919]; unhedged root-cause 3 [0] -> 23 [0]. I.e. the drop comes almost entirely from temporal_relation claims
    whose (first, then) channel pair recurs across events (2,080 of 5,108 such keys spanned > 1 event): pre-fix each was kept
    for only one event; post-fix every event keeps its own, and these are correct less often (4,919/11,355 = 0.433) than
    observations (0.672). free_text|oracle: unhedged root-cause 18 [0] -> 2,025 [0] (now one incorrect representative per
    event that has one, instead of one per group), temporal_relation 7,398 [627] -> 12,464 [1,177]. Root-cause claims enter
    precision exactly as before (unhedged = eligible + incorrect, hedged = not eligible). Mean-over-seeds claim precision,
    table_cite+abstain, oracle, pre -> post: Qwen2.5-3B 0.594 -> 0.450, 7B 0.631 -> 0.577, Qwen3-8B 0.691 -> 0.625,
    Qwen2.5-14B 0.648 -> 0.589, Qwen3-14B 0.687 -> 0.648, Qwen2.5-32B 0.649 -> 0.621; free_text rises slightly
    (e.g. Qwen3-8B 0.016 -> 0.017, Qwen2.5-3B 0.018 -> 0.026). AURC, claims/event and the localisation means also changed
    (full old/new tables per group in backup_pre_rcfix/compare/*.json; new numbers in seed_agg.md / KILL_TEST.md).
    **Kill test re-issued (same rule): FAIL for all three detectors**, now for a different reason: precision and rc_unsup/ev
    favour table_cite+abstain with paired CIs excluding 0 for Qwen2.5-3B/7B, Qwen3-8B/14B (e.g. Qwen3-8B oracle rc_unsup/ev
    0.000 vs 0.914, diff -0.916 [-0.932, -0.898]), but Qwen2.5-14B and Qwen2.5-32B write almost no unhedged root-cause claims
    even in free_text (0.001 per event per sample; unhedged in 1.2% / 0.4% of events) so the paired bootstrap upper bound is
    exactly 0 (diff -0.002 [-0.004, 0.000] and -0.001 [-0.002, 0.000] under oracle). Under the 3-seed t-CI all detectors would
    PASS. **Code swap:** src/run_scale.py (now delegating to clustered_score.py; byte-identical prompts and identical indep_sum
    to the rescoring path in a CPU smoke run), aggregate_seeds.py, kill_test.py, write_status.py were swapped in atomically
    at ~08:45-09:00 UTC 2026-11-16 while the LoRA v2 chain was in step t_train_7B (no eval/summary step running; pre-swap
    copies *.py.orig in backup_pre_rcfix/). The LoRA v2 evals therefore use the fixed scorer and compare against the rescored
    scale run. LoRA v1 outputs contain 0 parseable claims, so nothing there changes. Run-2 (T=0, n=1) numbers come from
    indep_score.summarise_groups (per-claim, no clustering) and were never affected. No prompt, threshold, hypothesis or
    generation changed; locked test never loaded.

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
