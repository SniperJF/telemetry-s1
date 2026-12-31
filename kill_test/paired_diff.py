"""Paired event-bootstrap comparison: regenerated LLM anchors minus deterministic baseline.

Per event, the metric is averaged over seeds (frozen_eval.py / strict_scorer.py seedavg per_event).
For each arm and baseline, take events where both have a defined per-event precision (eligible claim in both),
compute d_e = LLM_e - baseline_e, and bootstrap the mean over events: B = 2000, seed 0, percentile 95% CI
(numpy default_rng(0), same resampling as indep_score.bootstrap_ci). Also reports the unpaired marginal means
on all events of each arm and the number of common events.
Also: paired difference on strict precision restricted the same way.
usage: python paired_diff.py --frozen-base B.json --strict-base S.json --frozen-llm L.json --strict-llm T.json --out OUT.json
"""
import argparse, json
import numpy as np

METRICS = {"frozen": ("frozen", "claim_precision"), "strict": ("strict", "strict_precision")}


def boot(d, B=2000, seed=0):
    d = np.asarray(d, float)
    if len(d) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975)), "n": int(len(d))}


def marginal(pe, key):
    xs = [v[key] for v in pe.values() if v.get(key) is not None]
    return float(np.mean(xs)) if xs else None, len(xs)


def main():
    ap = argparse.ArgumentParser()
    for k in ("frozen-base", "strict-base", "frozen-llm", "strict-llm", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    src = {"frozen": (json.load(open(a.frozen_base))["seedavg"], json.load(open(a.frozen_llm))["seedavg"]),
           "strict": (json.load(open(a.strict_base))["seedavg"], json.load(open(a.strict_llm))["seedavg"])}
    res = {}
    for mk, (which, key) in METRICS.items():
        base_sa, llm_sa = src[which]
        # baseline groups: model|det|cond ; baseline model name det_python_baseline
        bmap = {}
        for g, v in base_sa.items():
            parts = g.split("|")
            det = parts[1]
            bmap[det] = v["per_event"]
        for g, v in sorted(llm_sa.items()):
            parts = g.split("|")
            cond = parts[0]
            if not cond.startswith("table_cite"):
                continue
            det = parts[1]
            if det not in bmap:
                continue
            bpe, lpe = bmap[det], v["per_event"]
            common = [e for e in sorted(set(bpe) & set(lpe)) if bpe[e].get(key) is not None and lpe[e].get(key) is not None]
            d = [lpe[e][key] - bpe[e][key] for e in common]
            bm, bn = marginal(bpe, key)
            lm, ln = marginal(lpe, key)
            res.setdefault(g, {})[mk] = {
                "n_common": len(common), "n_baseline": bn, "n_llm": ln,
                "baseline_marginal": bm, "llm_marginal": lm,
                "baseline_on_common": float(np.mean([bpe[e][key] for e in common])) if common else None,
                "llm_on_common": float(np.mean([lpe[e][key] for e in common])) if common else None,
                "diff": boot(d),
                "share_events_llm_higher": float(np.mean([x > 0 for x in d])) if d else None,
                "share_events_tie": float(np.mean([x == 0 for x in d])) if d else None,
            }
    json.dump(res, open(a.out, "w"), indent=1)
    f = lambda x: "NA" if x is None else f"{x:.3f}"
    for g, r in sorted(res.items()):
        for mk in ("frozen", "strict"):
            if mk not in r:
                continue
            x = r[mk]; dd = x["diff"]
            print(f"{g} [{mk}] n_common {x['n_common']} base {f(x['baseline_on_common'])} llm {f(x['llm_on_common'])} "
                  f"diff {f(dd['mean'])} [{f(dd['lo'])}, {f(dd['hi'])}] llm_marg {f(x['llm_marginal'])} (n {x['n_llm']}) base_marg {f(x['baseline_marginal'])} (n {x['n_baseline']})")


if __name__ == "__main__":
    main()
