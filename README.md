# Telemetry S1: code and analysis release

Code, frozen protocols, and per-claim analysis data for:

> **Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations**
> Jorge Ramón Fonseca Cacho, University of Nevada, Las Vegas

Repository: https://github.com/SniperJF/telemetry-s1

The paper compares small language models (prompted and LoRA fine-tuned Qwen models) with deterministic
"copy" scripts that write checkable claims about telemetry anomalies from an evidence table, on ESA-ADB
(Mission1, Mission2). Comparisons are made at matched claim yield, with event-bootstrap intervals.

## What is lost, and what can be reproduced

The trained LoRA adapters, the raw model generations, and the locked-test run directory
(runs/20261118_204524_test) were lost with the cloud GPU instance that held the project (see RECIPE.md).
Therefore:

- **Analysis-only reproduction (CPU):** the post-hoc analyses, tables and the figure computed from
  per-claim files and per-event score files can be regenerated from the files in data/ with
  bash reproduce_analysis.sh.
- **Full reproduction (GPU):** retraining the adapters and regenerating model outputs follows repro.sh
  and RECIPE.md. Retrained adapters are not bit-identical to the lost originals, so regenerated numbers
  can differ slightly from the paper. The locked test split was evaluated once by design
  (code/src/test_guard.py); any rerun is a post-hoc deviation and must be logged in
  prereg/PREREG_DEVIATIONS.md.

## Layout

| path | contents |
|---|---|
| repro.sh | full pipeline: environment, data, models, splits, LSTM detectors, SFT data, LoRA v2 training, development evaluation |
| reproduce_analysis.sh | analysis-only reproduction of the post-hoc results from data/ (CPU) |
| RECIPE.md | provenance: code identity, package versions, data sources, split hashes, model revisions, GPU hours, gaps |
| code/ | pipeline source (src/), configs, tools (data and model download), tests, checksums, requirements-lock.txt |
| kill_test/ | strict scorer, frozen-scorer evaluation, matched-yield code, kill-test results |
| analysis/ | post-hoc analysis scripts: filtered scripts, Holm correction, matched-yield controls, script and model rankers (rounds 4, 5 and 5b), tables, figure, coverage and onset-only rescore |
| ablations/ | post-hoc citation-isolation ablations and their frozen results |
| coverage_matched/ | coverage-matched analysis scripts |
| prereg/ | pre-registrations (PREREG.md, TEST_PREREG.md), hash files, deviation log items 1-17 (PREREG_DEVIATIONS.md) |
| data/ | per-claim files, per-event score files, ranker features, tuning configs and reference outputs used by the analysis scripts |
| results/ | summary result tables of the main runs |
| run_records/ | configs, summaries and adapter configs of the surviving development and training runs |
| RELEASE_NOTES.md | changes made for this release, including edits to frozen files |

## Environment

Analysis only (CPU):

~~~bash
python3.12 -m venv .venv_analysis
.venv_analysis/bin/pip install numpy pandas scipy scikit-learn matplotlib
~~~

Full pipeline (GPU): bash repro.sh creates code/.venv from code/requirements-lock.txt
(Python 3.12, vLLM, PyTorch, PEFT; versions in RECIPE.md section 1). Training and generation need one or
two GPUs with at least 80 GB each. Before any vLLM job, run source code/vllm_env.sh.

## Data

The raw telemetry is not redistributed here. Download it with bash code/tools/download_data.sh
(run from code/), which fetches:

- **ESA Anomaly Dataset (ESA-ADB)**: Zenodo record 15237121 (concept DOI 10.5281/zenodo.12528695),
  https://zenodo.org/records/15237121 . Benchmark code: https://github.com/kplabs-pl/ESA-ADB.git at commit
  67194d389c4aa33a9a61fa0715ebdac3002b11b2.
- **OPSSAT-AD**: Zenodo record 12588359, https://zenodo.org/records/12588359 (segments.csv, dataset.csv).
  Used by prep_splits.py; excluded from the development scale run and the test (deviation item 7).
- Synthetic generators: https://github.com/Rose-STL-Lab/AnomLLM.git at commit
  bf7827dfd63e5cd134f5b2412efc54175e5aee72 (code/tools/third_party.sh).

Splits are rebuilt with python src/prep_splits.py and checked against code/checksums/splits.sha256
(recorded hashes in RECIPE.md section 2). Base models are public Qwen checkpoints
(code/tools/download_base_models.py); their revisions were not pinned (see RECIPE.md, Gaps).

## Running

Full run (GPU):

~~~bash
bash repro.sh                          # env data models splits lstm sft train dev
STEPS="env data" bash repro.sh         # a subset
~~~

Analysis-only run (CPU):

~~~bash
PYTHON=.venv_analysis/bin/python bash reproduce_analysis.sh repro_out
~~~

Outputs go to repro_out/ (JSON results, tables/, and logs/).

## Paper tables and figures

Labels refer to the paper's \label{...}. Commands are run by reproduce_analysis.sh unless noted.

| paper item | content | script | output |
|---|---|---|---|
| Table tab:baseline | deterministic baseline | main pipeline; summary in results/main_test.csv | needs raw outputs; not regenerated by the analysis-only run |
| Table tab:primary | models minus baseline, test | analysis/holm.py (paired differences) | repro_out/results/holm_24_per_scorer.json |
| Table tab:matched | micro precision at the baseline's yield | kill_test/matched_yield.py | data/reference_outputs/matched_regen_test.json |
| Table tab:filtered | filtered scripts | analysis/compare.py | repro_out/results/ |
| Figure fig:yield | precision and coverage against yield, with the K=4 curve (round 5b) | analysis/r5_figure.py on the round 5b output | repro_out/tables/fig_r5_precision_coverage_vs_yield.pdf |
| Tables tab:ranker, tab:global | GBM-ranked scripts, per-event and global thinning | analysis/r4_rankers.py, analysis/r4_control.py, analysis/r4_tables.py | repro_out/r4/, repro_out/tables/ |
| Table tab:matched-control | matched-yield control | analysis/matched_yield_analysis1.py, analysis/matched_yield_control.py | repro_out/results/matched_yield* |
| Tables tab:marginal, tab:tc, tab:dev | prompted models, no-abstention condition, development | main pipeline; summaries in results/ | needs raw outputs; not regenerated by the analysis-only run |
| Table tab:ablation | citation-isolation ablations | ablations/aggregate_ablation.py | ablations/results_20261215/ (frozen aggregates included) |
| Table tab:example | worked example | analysis/worked_example.py | data/reference_outputs/worked_example_oracle_fixedc.json.gz |
| Table tab:onset | onset-only rescore of check (c) | analysis/analysis2_compare.py | repro_out/results/analysis2_onsetok.json |
| Tables tab:yield, tab:pairings, tab:dependence, tab:coverage | ranker pairings, ranker dependence, coverage (round 5b, which supersedes round 5) | analysis/r5_rankers.py, analysis/r5_control.py, analysis/r5_tables.py | repro_out/r5b/, repro_out/r5b_table_headline_pairings.tex, repro_out/r5b_table_ranker_dependence.tex, repro_out/r5b_table_coverage.tex |
| Round 5b: all nine ranker pairings | full pairing table | analysis/r5b_tables.py | repro_out/r5b_table_all_pairings.tex |
| Round 5b: below the matched yield | symmetric results at 1, 2 and 3 claims per event | analysis/r5b_tables.py | repro_out/r5b_table_below_matched.tex |
| Tables tab:strat, tab:strat-full | mission-stratified bootstraps | analysis/r4_control.py, analysis/r4_fullout.py | repro_out/r4/out/ |
| Table tab:retrain | original vs retrained adapters, development | repro.sh (dev step) | needs GPU retraining |
| Multiplicity (Holm) | 24 comparisons per scorer | analysis/holm.py | repro_out/results/holm_24_per_scorer.json |

Round 5b corrects round 5: the development "Telemanom" rows used to fit the model's learned rankers in round 5
came from the static-threshold LSTM (lstm_static), not from the Telemanom detector used at test time. Round 5b
refits those rankers with development Telemanom claims rebuilt from the 15 December ablation development run
(data/round5b/). The round 5 outputs are still produced, in repro_out/r5/ and with the figure suffix
fig_r5_round5_superseded, for comparison only. analysis/round5b_prep.sh rebuilds the round 5b per-claim files
from the raw ablation development outputs, which are not included (about 192 MB).

Reference outputs of the original runs are in data/reference_outputs/ for comparison.

## Tests

CPU unit tests of the scorers and verifier:

~~~bash
cd code && ../.venv_analysis/bin/python -m pytest -q tests
~~~

## License and citation

Code is released under the Apache License 2.0 (LICENSE). See CITATION.cff.
