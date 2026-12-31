# Item 4 LoRA SFT vs prompting-only (20261115_182258_lora vs 20261115_055836_scale)

LoRA trained on TRAIN-split programmatic targets (PREREG_DEVIATIONS item 12); evaluated on the same DEV prompts as the scale run (table_cite +/- abstain, three detectors, REMOVE/CONTRADICT), n=8 T=0.7, seeds 0-2, independent scorer.
CIs: t = 95% t-interval over per-seed means; paired = 95% event-bootstrap of the seed-averaged per-event difference (LoRA - base) on common events (2000 resamples, seed 0).

## Qwen2.5-7B-Instruct-lora-sft: FAILED -- LoRA training diverged to NaN; eval outputs present but contain 0 scoreable claims

- Eval: eval files PRESENT, status=empty: seeds [0, 1, 2], n_samples=59328, parseable samples=0, n_claims=0, degenerate (single repeated unit) samples=59328 (100.0%), most common degenerate prefix 'locklocklock'.
- Training: training DIVERGED: first non-finite logged loss at step 60 (logged every 10 steps; last finite logged step 50), val_loss [nan, nan].
- No LoRA-vs-base comparison is possible for this model (nothing to score).

  - seed 0: status=empty n_samples=19776 n_claims=0 degenerate=19776 indep_sum groups=0 malformed.n_claims=0
  - seed 1: status=empty n_samples=19776 n_claims=0 degenerate=19776 indep_sum groups=0 malformed.n_claims=0
  - seed 2: status=empty n_samples=19776 n_claims=0 degenerate=19776 indep_sum groups=0 malformed.n_claims=0

## Qwen2.5-3B-Instruct-lora-sft: FAILED -- LoRA training diverged to NaN; eval outputs present but contain 0 scoreable claims

- Eval: eval files PRESENT, status=empty: seeds [0, 1, 2], n_samples=59328, parseable samples=0, n_claims=0, degenerate (single repeated unit) samples=59328 (100.0%), most common degenerate prefix 'locklocklock'.
- Training: training DIVERGED: first non-finite logged loss at step 60 (logged every 10 steps; last finite logged step 50), val_loss [nan, nan].
- No LoRA-vs-base comparison is possible for this model (nothing to score).

  - seed 0: status=empty n_samples=19776 n_claims=0 degenerate=19776 indep_sum groups=0 malformed.n_claims=0
  - seed 1: status=empty n_samples=19776 n_claims=0 degenerate=19776 indep_sum groups=0 malformed.n_claims=0
  - seed 2: status=empty n_samples=19776 n_claims=0 degenerate=19776 indep_sum groups=0 malformed.n_claims=0

