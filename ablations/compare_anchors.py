"""Compare regenerated TEST anchors (table_cite, free_text; +/- abstain) with the published v0.6.3 test numbers
(results/main_test.csv in the private code backup at 5a4b456; claim precision = pooled event-bootstrap CI).

POST-HOC deviation (Appendix L). Regenerated anchors are aggregated exactly as the paper: per event average over seeds,
bootstrap over events, B=2000, seed 0 (same routine as indep_score.bootstrap_ci).

Match rule (fixed before looking at the regenerated numbers):
  a cell MATCHES if the regenerated mean lies inside the published 95% CI, OR the published mean lies inside the
  regenerated 95% CI, OR the two 95% CIs overlap.
  The anchor check PASSES if every primary cell matches: table_cite+abstain and table_cite for all 4 models x 3 detectors,
  and free_text / free_text+abstain for the two base models.
usage: python compare_anchors.py --agg runs/abl_test/anchors_agg.json --published results/main_test.csv --out anchors_vs_published
"""
import argparse
import csv
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--agg", required=True)
ap.add_argument("--published", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

NAME = {  # regenerated model name -> published model name
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen2.5-3B-Instruct": "Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct-lora-sft-v2-retrain": "Qwen2.5-7B-Instruct-lora-sft-v2",
    "Qwen2.5-3B-Instruct-lora-sft-v2-retrain": "Qwen2.5-3B-Instruct-lora-sft-v2",
}
pub = {}
for row in csv.DictReader(open(a.published)):
    m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", row["claim precision"])
    if m:
        pub[(row["model"], row["detector"], row["condition"])] = tuple(float(x) for x in m.groups())

agg = json.loads(Path(a.agg).read_text())
L = ["# Regenerated test anchors vs published v0.6.3 (post-hoc deviation, Appendix L)", "",
     "Claim precision, pooled event bootstrap (B=2000, seed 0). Match = regenerated mean in published CI, or published mean in regenerated CI, or CIs overlap.", "",
     "| model | detector | condition | published | regenerated | diff | match |", "|---|---|---|---|---|---|---|"]
res = {"cells": [], "primary_fail": []}
for key, v in sorted(agg["levels"].items()):
    cond, det, model = key.split("|")
    if not (cond.startswith("table_cite") or cond.startswith("free_text")) or cond.startswith("table_nocite"):
        continue
    pm = NAME.get(model, model)
    p = pub.get((pm, det, cond))
    r = v.get("claim_precision")
    if p is None or r is None:
        L.append(f"| {pm} | {det} | {cond} | {'-' if p is None else p} | {'-' if r is None else r} | - | n/a |")
        continue
    ok = (p[1] <= r["mean"] <= p[2]) or (r["lo"] <= p[0] <= r["hi"]) or (r["lo"] <= p[2] and p[1] <= r["hi"])
    primary = True
    if cond.startswith("free_text") and "lora" in model:
        primary = False  # LoRA models had no free_text condition in the paper
    res["cells"].append({"model": pm, "det": det, "cond": cond, "published": p, "regen": r, "match": ok, "primary": primary})
    if primary and not ok:
        res["primary_fail"].append(f"{pm}|{det}|{cond}")
    L.append(f"| {pm} | {det} | {cond} | {p[0]:.3f} [{p[1]:.3f}, {p[2]:.3f}] | {r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
             f"{r['mean'] - p[0]:+.3f} | {'yes' if ok else 'NO'}{'' if primary else ' (secondary)'} |")
res["pass"] = not res["primary_fail"]
L += ["", f"Primary cells compared: {sum(c['primary'] for c in res['cells'])}; failures: {len(res['primary_fail'])} {res['primary_fail']}",
      f"ANCHOR CHECK: {'PASS' if res['pass'] else 'FAIL'}"]
Path(a.out + ".md").write_text("\n".join(L) + "\n")
Path(a.out + ".json").write_text(json.dumps(res, indent=1))
print("\n".join(L))
