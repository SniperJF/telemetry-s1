"""Derive compact per-model x seed x condition x detector score rows from the frozen runner's
indep_sum_*.json summaries (written by ablations/run_ablation.py / run_ablation_dev.py via
clustered_score.summarise_clustered). Summary-level numbers only; per-event values are not copied.
usage: python extract_rows.py <src_dir_with_indep_sum> <out_dir>"""
import csv, glob, json, os, re, sys
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
METRICS = ["claim_precision", "channel_acc", "iou", "direction_acc", "claims_per_event",
           "rc_unsup_clustered_per_event", "unsupported_root_cause_per_event", "rc_unhedged_any_event",
           "rc_unhedged_sample_rate", "rc_any_sample_rate", "abstain_sample_frac", "abstain_event_rate"]
rows, pev = [], []
PE_METRICS = ["claim_precision", "channel_acc", "iou", "direction_acc", "claims_per_event", "unsupported_root_cause_per_event"]
for f in sorted(glob.glob(os.path.join(src, "indep_sum_*_seed*.json"))):
    m = re.match(r"indep_sum_(.+)_seed(\d+)(?:_(anchors|ablations))?\.json$", os.path.basename(f))
    model, seed, arm = m.group(1), int(m.group(2)), (m.group(3) or "all")
    for g, s in json.load(open(f)).items():
        cond, det, perturb, gm, gs = g.split("|")
        r = {"model": model, "seed": seed, "arm": arm, "condition": cond, "detector": det, "perturbation": perturb,
             "n_events": s.get("n_events"), "n_samples": s.get("n_samples"),
             "n_clustered_eligible": s.get("n_clustered_eligible"), "aurc": s.get("aurc"),
             "scorer_version": s.get("scorer_version"), "source_file": os.path.basename(f)}
        for k in METRICS:
            v = s.get(k)
            if isinstance(v, dict):
                r[k] = v.get("mean"); r[k + "_lo"] = v.get("lo"); r[k + "_hi"] = v.get("hi"); r[k + "_n"] = v.get("n")
            else:
                r[k] = v
        for mk in ("malformed_citations", "malformed_clustered"):
            v = s.get(mk) or {}
            r[mk + "_total"] = v.get("total"); r[mk + "_rate"] = v.get("rate_per_observation_claim")
        rows.append(r)
        for eid, d in (s.get("per_event") or {}).items():
            pev.append({"model": model, "seed": seed, "arm": arm, "condition": cond, "detector": det, "event_id": eid,
                        **{k: d.get(k) for k in PE_METRICS}})
rows.sort(key=lambda r: (r["model"], r["seed"], r["arm"], r["condition"], r["detector"]))
cols = list(rows[0].keys())
with open(os.path.join(out, "per_model_seed_rows.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
with open(os.path.join(out, "per_model_seed_rows.json"), "w") as fh:
    json.dump(rows, fh, indent=1)
pev.sort(key=lambda r: (r["model"], r["seed"], r["arm"], r["condition"], r["detector"], r["event_id"]))
with open(os.path.join(out, "per_event_rows.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pev[0].keys())); w.writeheader(); w.writerows(pev)
print(len(rows), "summary rows;", len(pev), "per-event rows")
