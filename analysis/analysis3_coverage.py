"""CPU analysis 3: coverage under the two definitions found in the Telemetry S1 sources (rebuilt test split).
  per-run  : for each seed, share of scored events with >= 1 eligible clustered claim; averaged over seeds
             (kill_test/frozen_eval.py, used in RESULTS_kill_test.md and Tables 1 and 5 of v0.9).
  any-seed : share of scored events where the seed-averaged precision is defined, i.e. >= 1 eligible claim in at least
             one seed (filtered_script/compare.py, used in RESULTS_filtered_script.md).
For the deterministic scripts (one run) the two coincide. Inputs: the GPU server killtest_work/work/frozen_regen_test.json,
frozen_base_test.json and analysis_work/work/frozen_filt_test_*.json (committed scorer outputs).
usage: python analysis3_coverage.py OUT.json
"""
import gzip, json, os, sys
from collections import defaultdict
from pathlib import Path
D = Path(os.environ.get("TS1_DATA", Path(__file__).resolve().parents[1] / "data"))
srcs = {"llm": D / "scores/test/frozen_regen_test.json.gz", "plain": D / "scores/test/frozen_base_test.json.gz",
        "filt_k4": D / "scores/filtered/frozen_filt_test_k4.json.gz", "filt_primary": D / "scores/filtered/frozen_filt_test_primary.json.gz",
        "filt_sign": D / "scores/filtered/frozen_filt_test_sign.json.gz"}
out = {}
for src, p in srcs.items():
    d = json.load(gzip.open(p) if str(p).endswith('.gz') else open(p))
    per = defaultdict(dict)
    for g, v in d["groups"].items():
        base, s = g.rsplit("|seed", 1)
        per[base][int(s)] = v["per_event"]
    for base, seeds in per.items():
        if not base.startswith("table_cite+abstain|") or "|none|" not in base:
            continue
        evs = sorted(set().union(*[set(x) for x in seeds.values()]))
        run = [sum(seeds[s].get(e, {}).get("claim_precision") is not None for e in evs) / len(evs) for s in sorted(seeds)]
        anys = sum(any(seeds[s].get(e, {}).get("claim_precision") is not None for s in seeds) for e in evs) / len(evs)
        out[f"{src}|{base}"] = {"n_events": len(evs), "n_seeds": len(seeds), "per_run_mean": sum(run) / len(run), "per_run_by_seed": run, "any_seed": anys}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in sorted(out.items()):
    print(f"{k}: n={v['n_events']} seeds={v['n_seeds']} per-run {v['per_run_mean']:.3f} {['%.3f' % x for x in v['per_run_by_seed']]} any-seed {v['any_seed']:.3f}")
