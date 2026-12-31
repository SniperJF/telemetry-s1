"""Aggregate a Telemetry S1 ablation run (runs/abl_dev or runs/abl_test) scored by the frozen official scorer.

Reads indep_sum_<model>_seed<k>.json written by run_ablation.py (per-event values from clustered_score.summarise_clustered).
CIs follow the paper: pooled event bootstrap, per event average the metric over seeds, then bootstrap events
(B=2000, numpy default_rng(0)); paired differences on the events common to both arms (and with a value in both).
Comparisons:
  (A) table_nocite[+abstain] minus table_cite[+abstain], same detector.
  (B) free_loc[+abstain]|det minus free_text[+abstain] (free_text has no detector output; stored under the first detector).
  anchor check: table_cite[+abstain] minus free_text[+abstain].
Never modifies any scorer. CPU only.
usage: python aggregate_ablation.py --run runs/abl_dev --out runs/abl_dev/ablation_agg
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED = 2000, 0
METRICS = ["claim_precision", "channel_acc", "iou", "direction_acc", "claims_per_event",
           "unsupported_root_cause_per_event"]


def boot(vals):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(vals) == 0:
        return None
    rng = np.random.default_rng(SEED)
    means = rng.choice(vals, size=(B, len(vals)), replace=True).mean(axis=1)
    return {"mean": float(vals.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975)),
            "n_events": int(len(vals))}


def fmt(d, sign=False):
    if d is None:
        return "-"
    s = "+" if sign else ""
    return f"{d['mean']:{s}.3f} [{d['lo']:{s}.3f}, {d['hi']:{s}.3f}]"


def load(run: Path):
    # data[(cond, det, model)][seed] = per_event dict
    data = defaultdict(dict)
    for f in sorted(run.glob("indep_sum_*_seed*.json")):
        m = re.match(r"indep_sum_(.+)_seed(\d+)(?:_(anchors|ablations))?\.json$", f.name)
        model, seed = m.group(1), int(m.group(2))
        summ = json.loads(f.read_text())
        for g, s in summ.items():
            cond, det, perturb, gm, gs = g.split("|")
            assert perturb == "none", g
            data[(cond, det, model)][seed] = s["per_event"]
    return data


def per_event_seedavg(by_seed, metric):
    ev = defaultdict(list)
    for seed, pe in by_seed.items():
        for eid, d in pe.items():
            v = d.get(metric)
            if v is not None and np.isfinite(v):
                ev[eid].append(float(v))
    return {eid: float(np.mean(v)) for eid, v in ev.items()}


def paired(a_by_seed, b_by_seed, metric):
    a, b = per_event_seedavg(a_by_seed, metric), per_event_seedavg(b_by_seed, metric)
    common = sorted(set(a) & set(b))
    diffs = [a[e] - b[e] for e in common]
    out = boot(diffs)
    if out is not None:
        rng = np.random.default_rng(SEED)
        d = np.asarray(diffs)
        idx = rng.integers(0, len(d), size=(B, len(d)))
        bm = d[idx].mean(axis=1)
        out["p_two_sided"] = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    data = load(run)
    models = sorted({k[2] for k in data})
    dets = sorted({k[1] for k in data})
    first_det = "oracle"
    res = {"run": str(run), "bootstrap": {"B": B, "seed": SEED, "type": "pooled event bootstrap, seeds averaged per event"},
           "levels": {}, "paired": {}}
    L = [f"# Ablation aggregate: {run.name}", "",
         "Frozen official scorer (clustered_score). Pooled event bootstrap, B=2000, seed 0; seeds averaged per event.", ""]
    for model in models:
        L += [f"## {model}", "", "| condition | detector | seeds | n_ev | claim_prec | ch_acc | IoU | dir_acc | claims/ev | rc_unsup/ev |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        keys = sorted([k for k in data if k[2] == model], key=lambda k: (k[0], k[1]))
        for (cond, det, _) in keys:
            by = data[(cond, det, model)]
            row = {m: boot(list(per_event_seedavg(by, m).values())) for m in METRICS}
            res["levels"][f"{cond}|{det}|{model}"] = {"seeds": sorted(by), **row}
            nev = row["claim_precision"]["n_events"] if row["claim_precision"] else 0
            L.append(f"| {cond} | {det} | {len(by)} | {nev} | " + " | ".join(fmt(row[m]) for m in METRICS) + " |")
        L += ["", f"### Paired differences, {model} (claim precision unless noted)", "",
              "| comparison | detector | d claim_prec | d ch_acc | d IoU | d claims/ev |", "|---|---|---|---|---|---|"]
        comps = []
        for suf in ("", "+abstain"):
            for det in dets:
                comps.append(("A: table_nocite - table_cite", suf, det, (f"table_nocite{suf}", det), (f"table_cite{suf}", det)))
                comps.append(("B: free_loc - free_text", suf, det, (f"free_loc{suf}", det), (f"free_text{suf}", first_det)))
                comps.append(("anchor: table_cite - free_text", suf, det, (f"table_cite{suf}", det), (f"free_text{suf}", first_det)))
                comps.append(("B2: free_loc - table_cite", suf, det, (f"free_loc{suf}", det), (f"table_cite{suf}", det)))
        for name, suf, det, ka, kb in comps:
            A_, B_ = data.get(ka + (model,)), data.get(kb + (model,))
            if not A_ or not B_:
                continue
            pr = {m: paired(A_, B_, m) for m in ("claim_precision", "channel_acc", "iou", "claims_per_event")}
            label = f"{name.split(':')[0]}: {ka[0]} - {kb[0]}"
            res["paired"][f"{label}|{det}|{model}"] = pr
            L.append(f"| {label} | {det} | " + " | ".join(fmt(pr[m], sign=True) for m in
                                                         ("claim_precision", "channel_acc", "iou", "claims_per_event")) + " |")
        L.append("")
    Path(args.out + ".json").write_text(json.dumps(res, indent=1))
    Path(args.out + ".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
