"""Score raw run_scale-format outputs (LLM or deterministic baseline) with the FROZEN official scorer, unchanged.

Frozen path: run_scale.score_samples -> clustered_score.score_samples + summarise_clustered
("clustered_score rcfix 2026-11-16", the scorer used by the locked test). No frozen file is modified.

Adds, from the same per-event blocks:
  * coverage  = share of scored events with >= 1 eligible clustered claim (claim_precision is not NaN)
  * yield     = eligible clustered claims per scored event (claims_per_event, mean over all scored events)
  * abstention= abstain_sample_frac, abstain_event_rate
  * seed averaging: per-event metrics averaged over seeds, then the paper's bootstrap (indep_score.bootstrap_ci,
    B=2000, seed 0) over events.
usage: python frozen_eval.py --src FROZEN_SRC_DIR --run RAW_DIR --events E.json --windows W.pkl --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_raw(path):
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True, help="dir with prompts_index.json and raw_*.jsonl")
    ap.add_argument("--events", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import run_scale as rs  # frozen
    import clustered_score as cs  # frozen
    from indep_score import bootstrap_ci  # frozen

    run = Path(a.run)
    events = json.loads(Path(a.events).read_text())
    windows = pickle.loads(Path(a.windows).read_bytes())
    index = json.loads((run / "prompts_index.json").read_text())
    by_pid = {p["pid"]: p for p in index}
    result = {"scorer": "frozen: run_scale.score_samples -> clustered_score rcfix 2026-11-16", "groups": {}, "seedavg": {}}
    per_seed_events = defaultdict(dict)  # group-without-seed -> seed -> per_event
    for rawf in sorted(run.glob("raw_*.jsonl")):
        stem = rawf.stem[4:]
        model, seed = stem.rsplit("_seed", 1)
        if a.models and model not in a.models.split(","):
            continue
        seed = int(seed)
        recs = load_raw(rawf)
        prompts, texts = [], []
        for r in recs:
            p = dict(by_pid[r["pid"]])
            for k in ("event_id", "det", "condition", "abstain", "perturb"):
                if k in r and r[k] != p[k]:
                    raise SystemExit(f"prompt mismatch pid {r['pid']} field {k}")
            p["tol_s"] = float(windows[p["event_id"]]["tol_s"])
            prompts.append(p)
            s = r["samples"]
            texts.append(s if isinstance(s, list) else [s])
        n_samples = max(len(t) for t in texts)
        _, clustered = rs.score_samples(prompts, texts, events, windows, model, seed, n_samples)
        evg = defaultdict(set)
        for p in prompts:
            evg[cs.group_name(p, model, seed)].add(p["event_id"])
        summ = rs.summarise_clustered(clustered, evg, n_samples=n_samples)
        for g, s in summ.items():
            pe = s["per_event"]
            cov = [0.0 if pe[e]["claim_precision"] is None else 1.0 for e in pe]
            result["groups"][g] = {
                "n_events": s["n_events"], "n_samples": n_samples,
                "claim_precision": s["claim_precision"], "claims_per_event": s["claims_per_event"],
                "coverage": bootstrap_ci(cov),
                "channel_acc": s["channel_acc"], "iou": s["iou"], "direction_acc": s["direction_acc"],
                "abstain_sample_frac": s["abstain_sample_frac"], "abstain_event_rate": s["abstain_event_rate"],
                "unsupported_root_cause_per_event": s["unsupported_root_cause_per_event"],
                "aurc": s["aurc"], "per_event": pe,
            }
            base = g.rsplit("|seed", 1)[0]
            per_seed_events[base][seed] = pe
    for base, seeds in per_seed_events.items():
        allev = sorted(set().union(*[set(v) for v in seeds.values()]))
        agg = {}
        for e in allev:
            vals = [seeds[s][e] for s in seeds if e in seeds[s]]
            agg[e] = {}
            for m in ("claim_precision", "claims_per_event", "abstain_sample_frac", "abstain_event_rate", "channel_acc",
                      "iou", "direction_acc", "unsupported_root_cause_per_event"):
                xs = [v[m] for v in vals if v.get(m) is not None]
                agg[e][m] = float(np.mean(xs)) if xs else None
            agg[e]["coverage"] = float(np.mean([0.0 if v["claim_precision"] is None else 1.0 for v in vals]))
        result["seedavg"][base] = {
            "seeds": sorted(seeds), "n_events": len(allev),
            **{m: bootstrap_ci([agg[e][m] for e in allev]) for m in ("claim_precision", "coverage", "claims_per_event",
                                                                   "abstain_sample_frac", "abstain_event_rate",
                                                                   "channel_acc", "iou", "direction_acc",
                                                                   "unsupported_root_cause_per_event")},
            "per_event": agg,
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1, default=str))
    for base, s in sorted(result["seedavg"].items()):
        f = lambda d: "NA" if d["mean"] is None else f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
        print(base, "seeds", s["seeds"], "n", s["n_events"], "prec", f(s["claim_precision"]), "cov", f(s["coverage"]),
              "yield", f(s["claims_per_event"]), "abst", f(s["abstain_sample_frac"]))


if __name__ == "__main__":
    main()
