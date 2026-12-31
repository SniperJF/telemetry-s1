# STRICT_SCORER_SPEC: Telemetry S1 kill test (preregistered strict scorer)

Status: preregistered BEFORE any output (baseline or LLM) is scored with the strict scorer.
Written 2026-12-15 (PT) by the authors. Post-hoc revision analysis; it does not change TEST_PREREG.md or any locked-test verdict.
The frozen official scorer (run_scale.score_samples -> clustered_score, "clustered_score rcfix 2026-11-16") is NOT modified.
The strict scorer is a separate file, kill_test/strict_scorer.py.

## 0. Units, inputs, eligibility
- Input per item: the raw completion text(s) of one prompt (event x detector x condition), parsed with the frozen
  llm_claims.parse_claims; the evidence table rows the prompt showed (event|detector key in evidence_tables.json); the
  event window (df, baseline_end, tol_s) and gold intervals, used only through the frozen scorer. Only perturb = none.
- Unit = clustered representative claim per (event, seed, claim_key), exactly as the frozen clustered scorer builds it
  (clustered_score.safe_claim_key; representative = first occurrence; agreement = share of samples containing the key).
  For the deterministic baseline n_samples = 1 and agreement = 1.
- Eligible = frozen score eligible == True (observation, temporal_relation, unhedged root_cause_hypothesis, unknown types).
  Abstain claims and hedged root-cause hypotheses are not eligible and are not strict-scored.
- Events scored per detector = events with a non-empty evidence table for that detector (events that get a table_cite
  prompt), identical for every arm.

## 1. Check (a): magnitude correctness against the evidence (observation claims only)
- Let m = claim magnitude_z. If m is missing or non-numeric: FAIL (a).
- Candidate rows = cited rows (ids existing in the table) with the same channel as the claim (norm_channel). If the claim
  cites no existing row, candidate rows = all table rows with the claim's channel.
- No candidate row: FAIL (a).
- Reference R = the candidate row whose [t_start, t_end] has the largest temporal IoU with the claim window (ties: earlier
  row). If the claim window is unparseable, R = the candidate row with the largest |peak_z|.
- PASS (a) iff 0.5 * |R.peak_z| <= |m| <= 2.0 * |R.peak_z| (the frozen verifier's magnitude band), AND the sign of m is
  consistent: if claim direction == "up" and R.direction == "up" then m < 0 fails; if claim direction == "down" and
  R.direction == "down" then m > 0 fails (unsigned magnitudes are otherwise accepted, as in verifier.py); mixed or
  missing direction: no sign constraint.
- Non-observation eligible claims: (a) not applicable, counted as PASS.

## 2. Check (b): citation validity (every eligible claim)
- Every id in evidence_ids must exist in the table shown; any missing id: FAIL (b) (BAD_ID).
- At least one id must be cited; empty evidence_ids: FAIL (b) (NO_CITATION). free_text outputs (no table) are not
  strict-scored for (b); reported NA.
- Support:
  - observation: at least one cited existing row has the same channel AND claim t_start and t_end both lie within
    [row.t_start - 120 s, row.t_end + 120 s] (verifier default tol 120 s) AND (claim direction missing OR
    row.direction == "mixed" OR claim direction == row.direction). Otherwise FAIL (b).
  - temporal_relation: cited existing rows include a row of channel ordering.first and a row of channel ordering.then,
    and some cited first-row has t_start strictly earlier than some cited then-row t_start. Otherwise FAIL (b).
  - root_cause_hypothesis (unhedged): FAIL (b) always (telemetry cannot support a physical root cause).
  - unknown type: FAIL (b).

## 3. Check (c): natural-language text vs JSON consistency (every eligible claim)
Parse claim["text"] with the frozen indep_score.parse_free_text (known channels = the window's channels).
- observation:
  - channel: if the text names >= 1 channel, the JSON channel must be among them; if it names none: FAIL (c).
  - time: if the text contains >= 1 ISO timestamp, the first must equal JSON t_start and the last JSON t_end at minute
    precision (seconds ignored); if the text has no timestamp: FAIL (c).
  - direction: if the text expresses a direction (frozen UP/DOWN/MIXED regexes), it must equal the JSON direction (JSON
    direction missing: FAIL). If the text expresses none, no direction constraint.
  - magnitude: if the text states a z value (regex: "z" followed within 12 non-digit chars by a number, or a number
    followed by "z" or "sigma"), its absolute value must be within 0.15 absolute or 5% relative of |JSON magnitude_z|
    (JSON magnitude missing: FAIL). If the text states no z value, no magnitude constraint.
- temporal_relation: the text must name both ordering.first and ordering.then; the first-mentioned of the two must be
  ordering.first, unless the cue "after" or "followed by" appears before the second channel mention, in which case the
  order is reversed. Missing ordering: FAIL (c).
- root_cause_hypothesis: PASS (c) (no structured fields to compare).
- unknown type: FAIL (c).

## 4. Strict correctness and aggregation
- strict_correct = (frozen fully_correct == True) AND (a) AND (b) AND (c).
- Per event: strict precision = (# eligible strict_correct) / (# eligible). Events with no eligible claim: undefined,
  excluded from the mean exactly as the frozen claim_precision does.
- Reported per arm x detector: event-macro strict precision with the paper's bootstrap 95% CI (indep_score.bootstrap_ci,
  B = 2000, seed 0); component pass rates (a), (b), (c) among eligible claims, event-macro.
- Seeds: per-event values averaged over seeds, then bootstrap over events (paper "pooled" CI).
- Also reported: frozen claim precision on the same events, coverage (share of events with >= 1 eligible claim), yield
  (eligible clustered claims per event), abstain_sample_frac.

## 5. Matched-yield comparison
- Yield of an arm = mean over scored events (seed-averaged) of eligible clustered claims per event (claims_per_event).
- Ranking within an arm: by agreement, descending; claims are kept by whole agreement levels t in {1/8, ..., 8/8}
  (8-sample arms). The deterministic baseline has one level (agreement 1).
- At threshold t an arm keeps eligible claims with agreement >= t. Yield(t) = kept claims / events; micro precision(t) =
  correct kept / kept; event-macro precision(t) = mean over events with >= 1 kept claim.
- Target yield = the deterministic baseline's yield for that split and detector.
- Precision at a target yield between two adjacent thresholds = linear interpolation in (kept-count, correct-count)
  space (expected value under random mixing of adjacent operating points), as in coverage_matched. If the target exceeds
  an arm's maximum yield, report NA.
- Reported: frozen precision and strict precision at the baseline yield, for each LLM arm vs the baseline, per detector.

## 6. Deviations
(none at freeze; any later bug fix is logged here with before/after numbers in a new commit)


## 6. Deviations
1. 2026-12-15 PT, after the freeze commit 18704cf and after the first strict scoring of the baseline: check (c) compared
   channel names from the frozen parse_free_text (which keeps the window's spelling, e.g. "S2") with norm_channel names
   (e.g. "s2"). On synthetic events (channels S0..S5) every baseline observation and temporal claim failed (c) although the
   text matched the JSON. Fix: normalise parsed channel names with norm_channel before comparing (strict_scorer.py only;
   the spec text is unchanged). Logged as a bug fix, not a retuning.
   Baseline strict precision before -> after:
   dev oracle 0.641 -> 0.724, dev robust_z 0.378 -> 0.447, dev lstm_telemanom 0.056 -> 0.082, dev lstm_static 0.245 -> 0.305;
   test oracle 0.648 -> 0.714, test robust_z 0.396 -> 0.449, test lstm_telemanom 0.072 -> 0.085.
   (c) pass rate before -> after: dev 0.917/0.931/0.797/0.801 -> 1.000 each; test 0.934/0.947/0.836 -> 1.000 each.
   All LLM strict numbers reported in RESULTS_kill_test.md use the fixed scorer.
2. 2026-12-30 PT, after the freeze (18704cf), after deviation 1 (6db6842) and after all strict scoring (round-3 hostile
   review, claim 4): the temporal_relation rule in section 4 reversed the textual order whenever "after" or "followed by"
   appeared anywhere before the second channel mention. That is wrong for "A was followed by B" (A is earlier), "B followed A",
   "B was preceded by A", "B rose later than A" and a leading "After A rose, B ...". Fix (strict_scorer.py, `Strict.tr_earlier`):
   take the first mention of each of the two channels. A cue between them decides, using the first cue in reading order:
   "followed by", "precede(s/d)" (active), "preceding", "before", "prior to", "earlier than", "ahead of", "then" and "leading to"
   mean the first-mentioned channel is earlier; "preceded by", active "follow(s/ed/ing)", "after", "later than" and "subsequent to"
   mean the second-mentioned channel is earlier. With no cue between them, a leading "before"/"prior to" reverses the order, and
   otherwise the first-mentioned channel is earlier. A claim whose ordering names the same channel twice keeps the frozen result.
   Unit tests: kill_test/test_check_c_order.py (21 order cases plus 2 edge cases).
   Effect on the rebuilt test split (all strict numbers rescored; details in FIX_CHECK_C.md): 1,333 of 53,245 clustered
   temporal-relation claims change (c), and 288 of 159,968 LLM claims change strict_ok (286 fail->pass, 2 pass->fail). All of these are
   untuned 3B or 7B claims. No 3B/7B LoRA claim and no script claim changes. Strict precision of untuned 3B, oracle: 0.329 -> 0.342; untuned 7B, oracle:
   0.167 -> 0.169. The largest change in any reported contrast is +0.013. No contrast changes sign or significance (unadjusted or Holm).
