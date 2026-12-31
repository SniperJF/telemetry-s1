"""Task 3a ablations (CPU, files only, no generation): 2x2 of {evidence table + citation requirement} x {abstention instruction}
re-using existing outputs: neither = free_text, abstain-only = free_text+abstain, citation-only = table_cite,
both = table_cite+abstain (perturb none). free_text arms are detector-independent (stored under the oracle label) and are
paired with each detector's table arms on common events.

Contrasts (paired event bootstrap, lora_summary.paired_boot definition: per-event seed average, common events, B=2000,
default_rng(0)): both-neither, citation_only-neither, abstain_only-neither, both-citation_only (abstention given table),
both-abstain_only (table given abstention), interaction = (both - citation_only) - (abstain_only - neither) on events common
to all four arms. Metrics: claim_precision, unsupported_root_cause_per_event, abstain_sample_frac, claims_per_event,
channel_acc, iou.

usage: python src/ablations.py --prompted runs/20261115_055836_scale:lstm_telemanom=lstm_static [more dirs] --out <dir> --tag DEV
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_verdict import load_dirs, boot_draws, seeds_list, ci_s  # noqa: E402
from lora_summary import N_BOOT, BOOT_SEED  # noqa: E402

ARMS = {"neither": "free_text", "abstain_only": "free_text+abstain", "citation_only": "table_cite", "both": "table_cite+abstain"}
CONTRASTS = [("both", "neither"), ("citation_only", "neither"), ("abstain_only", "neither"), ("both", "citation_only"),
             ("both", "abstain_only")]
METRICS = ["claim_precision", "unsupported_root_cause_per_event", "abstain_sample_frac", "claims_per_event", "channel_acc", "iou"]


def interaction(pe, metric):
    def avg(pes):
        acc = defaultdict(list)
        for p in pes:
            for eid, d in p.items():
                v = d.get(metric)
                if v is not None and np.isfinite(v):
                    acc[eid].append(float(v))
        return {e: float(np.mean(v)) for e, v in acc.items() if v}
    A = {k: avg(seeds_list(v)) for k, v in pe.items()}
    common = sorted(set.intersection(*[set(a) for a in A.values()]))
    if not common:
        return None
    d = np.array([(A["both"][e] - A["citation_only"][e]) - (A["abstain_only"][e] - A["neither"][e]) for e in common])
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)), "n": len(common)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompted", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="DEV")
    args = ap.parse_args()
    pe, conds, sources = load_dirs(args.prompted)
    models = sorted({k[3] for k in pe if k[0] == "free_text"})
    dets = sorted({k[1] for k in pe if k[0].startswith("table_cite")})
    res = {"sources": sources, "arms": ARMS, "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "cells": {}}
    for m in models:
        for det in dets:
            arm_pe = {"neither": pe.get(("free_text", "oracle", "none", m)), "abstain_only": pe.get(("free_text+abstain", "oracle", "none", m)),
                      "citation_only": pe.get(("table_cite", det, "none", m)), "both": pe.get(("table_cite+abstain", det, "none", m))}
            if any(v is None for v in arm_pe.values()):
                continue
            cell = {"model": m, "det": det, "arm_means": {}, "contrasts": {}, "interaction": {}}
            for arm, cname in ARMS.items():
                dd = "oracle" if cname.startswith("free_text") else det
                e = conds.get((cname, dd, "none", m))
                cell["arm_means"][arm] = {mt: ((e or {}).get("metrics", {}).get(mt, {}).get("pooled")) for mt in METRICS}
            for a, b in CONTRASTS:
                cell["contrasts"][f"{a}-{b}"] = {mt: boot_draws(seeds_list(arm_pe[a]), seeds_list(arm_pe[b]), mt)[0] for mt in METRICS}
            for mt in METRICS:
                cell["interaction"][mt] = interaction(arm_pe, mt)
            res["cells"][f"{m}|{det}"] = cell
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tag = args.tag.upper()
    (out / f"ablations_{tag.lower()}.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"# Ablations ({tag}): evidence table + citation x abstention instruction (2x2, existing outputs, no new generation)", "",
         "Arms: neither = free_text, abstain-only = free_text+abstain, citation-only = table_cite, both = table_cite+abstain. "
         "Paired event bootstrap (B=2000, seed 0) on common events; free_text arms are detector-independent.", ""]
    for mt in ["claim_precision", "unsupported_root_cause_per_event", "abstain_sample_frac"]:
        L += [f"## {mt}", "", "| model | det | neither | abstain-only | citation-only | both | both-neither | citation-neither | "
              "abstain-neither | both-citation (abstain effect) | both-abstain (table effect) | interaction |", "|" + "---|" * 12]
        for k, c in res["cells"].items():
            am = c["arm_means"]
            f = lambda d: "-" if not d or d.get("mean") is None else f"{d['mean']:.3f}"  # noqa: E731
            L.append(f"| {c['model']} | {c['det']} | {f(am['neither'][mt])} | {f(am['abstain_only'][mt])} | {f(am['citation_only'][mt])} | "
                     f"{f(am['both'][mt])} | " + " | ".join(ci_s(c["contrasts"][f"{a}-{b}"][mt]) for a, b in CONTRASTS) +
                     f" | {ci_s(c['interaction'][mt])} |")
        L.append("")
    (out / f"ABLATIONS_{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
