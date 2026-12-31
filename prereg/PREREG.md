# PREREG — S1: telemetry anomaly explanations with cited evidence + abstention

Written 2026-11-15 (UTC) BEFORE the first LLM run. Frozen via PREREG.sha256.

## Research question
Can a 3–8B instruction LLM turn anomaly-detector output on multichannel spacecraft telemetry into *checkable*,
evidence-cited claims, such that a deterministic numeric verifier can reject unsupported claims, and can an
abstention instruction remove unsupported physical root-cause claims?

## Hypotheses (confirmatory)
- **H1 (evidence + verifier lowers claim error at matched coverage).** Claims produced under `table_cite` (model sees the
  evidence table and must cite rows) have a lower claim error rate than claims produced under `free_text` (model sees
  only downsampled raw values, same JSON schema) at matched coverage on the risk–coverage curve; and selecting by
  verifier pass gives a strictly lower risk than selecting by model confidence at the same coverage.
- **H2 (abstention removes unsupported root-cause claims at small coverage loss).** Adding the abstention instruction
  reduces the rate of unhedged root-cause claims per event to < 0.05 (near zero), while the number of verifier-passing
  observation/temporal claims per event drops by < 20% relative to the no-abstention condition.
- **H3 (claims are grounded in the cited evidence).** Removing the strongest evidence row makes the claims that cited it
  disappear (responsive rate >= 0.8 under REMOVE); contradicting it (direction/sign flipped) makes the dependent claims
  flip direction or be rejected by the verifier (responsive rate >= 0.8 under CONTRADICT). A model that ignores the
  table would show responsive rates near 0.

## Data
- ESA-ADB (ESA Anomaly Dataset, Zenodo concept DOI 10.5281/zenodo.12528695 -> record 15237121), Mission1 (76 channels)
  and Mission2 (100 channels). Zip sha256 in data/esa_adb/SHA256SUMS. Events = label IDs with category
  "Anomaly" or "Rare Event" (both are operator-annotated per-channel deviation intervals; "Communication Gap" excluded).
  Mission1 anomaly events: 196 total; Mission2: 644 total. Channels 4..11 are differentiated (ESA-ADB preprocessing).
  Series are zero-order-hold resampled to 30 s.
- OPSSAT-AD (Zenodo 12588359), anomalous segments (434), single-channel.
- AnomLLM synthetic generators (point / trend / range / freq) with known injected intervals (clean ground truth).

## Splits (CHRONOLOGICAL, frozen; file sha256 of each index in data/splits/SPLITS.json)
Cut rule: last 30% of the *time span* of event onsets = LOCKED TEST; the later 25% of the remaining time = DEV; rest = TRAIN.
OPSSAT-AD events are clustered in time, so there the cut is by chronological *rank* (last 30% of events by onset).
| mission | cut_dev | cut_test (LOCKED) | n_train | n_dev | n_test | test index sha256 |
|---|---|---|---|---|---|---|
| mission1 | 2007-05-13T13:00:40.7349 | 2009-10-12T16:50:28.8642 | 109 | 33 | 54 | 7e0ccf90e0359aa60d94609babb12be9bddb7f51c7cb4d724464dfd5c284e54d |
| mission2 | 2001-11-01T01:48:45.552 | 2002-06-12T09:25:31.302 | 302 | 145 | 197 | 8cf63f0be584eaf5d936f740b958af73715632ae71392cab024d8030490bbf49 |
| opssat | 2022-06-02T04:47:17 | 2022-06-02T08:29:32 | 228 | 76 | 130 | a75e1f3674fa9109a4e0676444cef7f90f0a301efbd18a77012d7176329289ef |
**The locked test split is never run, tuned on, or inspected in this dispatch** (run.py asserts split != test).

## Pipeline (fixed for the first run; src/ at the frozen commit of this file)
1. Event window: [earliest gold onset − 6 h, min(latest gold end + 1 h, onset + 48 h)]; channels = gold channels (cap 6/8,
   earliest-onset first) + random distractor channels from the same mission (seeded).
2. Detector (documented, simple): per channel two robust traces in baseline-sigma units: z_local (residual from a 31-sample
   centred rolling median / MAD) and z_level (5-sample mean − baseline median / MAD); flag |z| > 5 after the baseline;
   merge gaps <= 10 samples; min 2 samples; keep <= 3 strongest intervals per channel. **Oracle detector** = gold intervals.
3. Evidence table rows: evidence_id, channel, t_start, t_end, duration_s, direction (up/down/mixed), peak_z, mean_shift_z,
   onset_lag_s (vs earliest row).
4. LLM (vLLM offline, temperature 0, seed 0): Qwen2.5-7B-Instruct (run 1), + Qwen2.5-3B-Instruct (run 2). Typed claims
   {observation, temporal_relation, root_cause_hypothesis, abstain} with evidence_ids, channel, times, direction,
   magnitude_z, ordering, confidence, hedged.
5. Verifier (deterministic): BAD_ID / NO_CITATION / CHANNEL_MISMATCH / TIME_OUTSIDE (tol = 300 s ESA, 30 s OPSSAT, 10 s
   synthetic) / DIRECTION_MISMATCH / MAGNITUDE_OFF (|claimed z| outside [0.5, 2] × |row peak_z|) / ORDERING_WRONG /
   ORDERING_UNCITED / ROOT_CAUSE_UNSUPPORTED (unless hedged and confidence <= 0.3). Abstain always passes.
   free_text claims (no citations possible) are verified against the hidden evidence rows of the same channel.

## Conditions
free_text ± abstention; table_cite ± abstention; each × {oracle, robust_z} detector (free_text is detector-independent);
"table_cite without verifier" = the same outputs scored before verifier filtering (claim_error_rate), "with verifier" =
the verifier-pass point of the risk–coverage curve. Perturbations (REMOVE, CONTRADICT of the strongest row) on
table_cite+abstention.

## Metrics
parse_rate; claim_error_rate (verifier rejections among non-abstain claims); risk–coverage (confidence threshold sweep
+ verifier-pass point); channel accuracy vs gold (+ random-channel baseline = |gold ∩ window| / |window|); onset error
(s) and interval IoU vs gold for observation claims; unhedged root-cause claims per event; abstain-event rate;
perturbation responsive rates.

## PASS/FAIL sanity criterion for the first small run (runs/*_small_dev)
PASS iff ALL of:
1. pipeline runs end to end on >= 25 ESA dev events (+ synthetic);
2. >= 90% of LLM outputs parse into the claim schema (per condition, 7B model);
3. hand-built verifier set (tests/test_verifier.py): rejection on 20 deliberately wrong claims >= 95% AND false rejection
   on 20 deliberately correct claims <= 5%;
4. channel accuracy of table_cite(+abstention) observation claims under the oracle detector > the random-channel baseline.
Anything else (H1–H3 numbers) is exploratory in run 1 and confirmatory only in the larger dev run (run 2) and later.

## Analysis plan / what counts as support
H1: compare risk at equal coverage (interpolated) table_cite vs free_text, 7B, oracle and robust_z separately.
H2: unhedged root-cause per event with vs without abstention; verified-claim count ratio.
H3: responsive rates from metrics.json["perturbation"].
Negative results will be reported as such.

## Deviations
Any change to this plan after freezing is logged in PREREG_DEVIATIONS.md with date and reason.
