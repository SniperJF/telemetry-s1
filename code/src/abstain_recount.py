"""Recount abstention from raw outputs (CPU), correcting the run_scale.summarise_clustered bug (fixed 2026-11-16,
PREREG_DEVIATIONS item 14) that dropped abstain claims before computing abstain_event_rate (=> 0 by construction).

Same parser (llm_claims.parse_claims) and same semantics as the fixed scorer: an event abstains in a group iff at least
one of its n samples contains a parsed claim of type "abstain" (clustered representatives are any-sample). Also writes
the sample-level fraction (share of the n samples that contain an abstain claim). Only abstention is recomputed; every
other metric is untouched.

usage: python src/abstain_recount.py --run runs/20261115_055836_scale   -> <run>/abstain_recount.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_claims import parse_claims  # noqa: E402
from indep_score import bootstrap_ci  # noqa: E402


def recount_file(f: Path, model: str, seed: int) -> dict:
    ev = defaultdict(lambda: defaultdict(list))  # group -> event -> [sample has abstain]
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            g = f"{r['condition']}{'+abstain' if r['abstain'] else ''}|{r['det']}|{r['perturb']}|{model}|seed{seed}"
            for s in r.get("samples") or []:
                cl = parse_claims(s) or []
                ev[g][r["event_id"]].append(any((c.get("type") or "").lower() == "abstain" for c in cl))
    out = {}
    for g, d in ev.items():
        any_ = {e: float(any(v)) for e, v in d.items()}
        frac = {e: float(np.mean(v)) for e, v in d.items()}
        out[g] = {"n_events": len(d), "per_event": any_, "per_event_sample_frac": frac,
                  "abstain_event_rate": bootstrap_ci(list(any_.values())),
                  "abstain_sample_frac": bootstrap_ci(list(frac.values()))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    res = {"run": run.name, "definition": "event abstains iff >=1 of its samples has a parsed claim of type 'abstain'; "
                                         "sample_frac = share of samples with an abstain claim", "groups": {}}
    for f in sorted(run.glob("raw_*_seed*.jsonl")):
        m = re.match(r"raw_(.+)_seed(\d+)\.jsonl$", f.name)
        res["groups"].update(recount_file(f, m.group(1), int(m.group(2))))
        print("recounted", f.name, flush=True)
    json.dump(res, open(run / "abstain_recount.json", "w"), indent=1)
    print("wrote", run / "abstain_recount.json", "groups", len(res["groups"]))


if __name__ == "__main__":
    main()
