"""Across-seed aggregation of a scale-style run (indep_sum_<model>_seed<k>.json [+ malformed_<model>_seed<k>.json]).

For each condition x detector x perturbation x model: mean over seeds and two 95% CIs
  * t-interval over the per-seed means (df = n_seeds - 1; needs >= 2 seeds)
  * pooled event bootstrap: per event, average the metric over seeds, then bootstrap events (2000 resamples, seed 0);
    needs the `per_event` block written by run_scale.py (scorer-robustness fix, 2026-11-15) -- files without it
    get "pooled": null and are flagged.
Risk-coverage curves are averaged over seeds on the common threshold grid. Works on whatever model x seed files exist
and lists what is missing. Never reads raw outputs or the locked test split.

usage: python src/aggregate_seeds.py --run runs/20261115_055836_scale [--prefix seed_agg]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from indep_score import bootstrap_ci, N_BOOT, BOOT_SEED  # noqa: E402

METRICS = ["claim_precision", "channel_acc", "iou", "direction_acc", "unsupported_root_cause_per_event",
           "abstain_event_rate", "claims_per_event",
           # per-sample metrics written by clustered_score.py (PREREG_DEVIATIONS item 15); absent in older files -> n=0 / null
           "rc_unhedged_any_event", "rc_unhedged_sample_rate", "rc_any_sample_rate", "abstain_sample_frac"]
SHORT = {"claim_precision": "claim_prec", "channel_acc": "ch_acc", "iou": "IoU", "direction_acc": "dir_acc",
         "unsupported_root_cause_per_event": "rc_unsup/ev", "abstain_event_rate": "abstain_ev", "claims_per_event": "claims/ev",
         "rc_unhedged_any_event": "rc_unh_any_ev", "rc_unhedged_sample_rate": "rc_unh_smp", "rc_any_sample_rate": "rc_any_smp",
         "abstain_sample_frac": "abst_smp"}
# nominal parameter counts (billions) taken from the model names; informational only (used as the x-axis of the scaling table)
NOMINAL_B = {"Qwen2.5-3B-Instruct": 3.0, "Qwen2.5-7B-Instruct": 7.0, "Qwen3-8B": 8.0, "Qwen2.5-14B-Instruct": 14.0,
             "Qwen3-14B": 14.0, "Qwen2.5-32B-Instruct": 32.0}
COVERAGE_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def parse_group(g: str):
    parts = g.split("|")
    if len(parts) != 5 or not parts[4].startswith("seed"):
        return None
    cond, det, perturb, model, seed = parts
    return {"cond": cond, "det": det, "perturb": perturb, "model": model, "seed": int(seed[4:])}


def t_ci(vals):
    xs = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(xs) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    if len(xs) == 1:
        return {"mean": float(xs[0]), "lo": None, "hi": None, "n": 1}
    from scipy import stats
    m, sd = float(xs.mean()), float(xs.std(ddof=1))
    h = float(stats.t.ppf(0.975, len(xs) - 1)) * sd / np.sqrt(len(xs))
    return {"mean": m, "lo": m - h, "hi": m + h, "n": int(len(xs)), "sd": sd}


def pooled_ci(per_event_by_seed, metric):
    """per_event_by_seed: list of {event_id: {metric: value}} (one per seed)."""
    if not per_event_by_seed or any(pe is None for pe in per_event_by_seed):
        return None
    ev = defaultdict(list)
    for pe in per_event_by_seed:
        for eid, d in pe.items():
            v = d.get(metric)
            if v is not None and np.isfinite(v):
                ev[eid].append(float(v))
    vals = [float(np.mean(v)) for v in ev.values() if v]
    out = bootstrap_ci(vals, n_boot=N_BOOT, seed=BOOT_SEED)
    out["n_events_with_value"] = len(vals)
    return out


def avg_curve(curves):
    """curves: list (per seed) of risk_coverage point lists from run_scale.rc_curve. Average on the threshold grid."""
    by_t = defaultdict(list)
    for c in curves:
        for p in c or []:
            if isinstance(p.get("threshold"), float) and p.get("risk") is not None:
                by_t[round(p["threshold"], 4)].append((p["coverage"], p["risk"]))
    pts = []
    for t in sorted(by_t):
        cov = [c for c, _ in by_t[t]]
        rk = [r for _, r in by_t[t]]
        pts.append({"threshold": t, "coverage": float(np.mean(cov)), "risk": float(np.mean(rk)), "n_seeds": len(rk)})
    return pts


def risk_at_coverage(curve, cov_grid=COVERAGE_GRID):
    """Interpolate the seed-averaged curve (coverage descending with threshold) at fixed coverage levels."""
    if not curve:
        return {}
    pts = sorted(curve, key=lambda p: p["coverage"])
    xs = [p["coverage"] for p in pts]
    ys = [p["risk"] for p in pts]
    out = {}
    for c in cov_grid:
        if c < xs[0] - 1e-9:
            out[str(c)] = None
        else:
            out[str(c)] = float(np.interp(min(c, xs[-1]), xs, ys))
    return out


def fmt(d, key="mean"):
    if not d or d.get(key) is None:
        return "-"
    if d.get("lo") is None:
        return f"{d[key]:.3f} [n=1]"
    return f"{d[key]:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def aggregate(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("indep_sum_*_seed*.json"))
    groups = {}
    seeds_by_model = defaultdict(set)
    has_per_event = {}
    empty_files = {}
    for f in files:
        m = re.match(r"indep_sum_(.+)_seed(\d+)\.json$", f.name)
        model, seed = m.group(1), int(m.group(2))
        seeds_by_model[model].add(seed)
        d = json.loads(f.read_text())
        has_per_event[f"{model}|seed{seed}"] = all("per_event" in v for v in d.values()) if d else False
        if not d:  # file present but nothing scored (e.g. degenerate outputs) -- never treat as "missing"
            empty_files[f"{model}|seed{seed}"] = f.name
        for g, s in d.items():
            pg = parse_group(g)
            if pg is None:
                continue
            groups[g] = (pg, s)
    malformed = {}
    for f in sorted(run_dir.glob("malformed_*_seed*.json")):
        mr = json.loads(f.read_text())
        malformed[f"{mr['model']}|seed{mr['seed']}"] = mr
    cfg_models = []
    if (run_dir / "config.yaml").exists():
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        cfg_models = [m["name"] for m in cfg.get("models", [])]
        cfg_seeds = list(cfg.get("llm_seeds", []))
    else:
        cfg_seeds = []
    # abstention recount from raw outputs (PREREG_DEVIATIONS item 14): run_scale.summarise_clustered dropped abstain claims
    # before 2026-11-16, so abstain_event_rate in indep_sum files of earlier runs is 0 by construction. If
    # abstain_recount.json exists, its abstain_event_rate (mean + per_event) replaces the indep_sum value.
    abst_src = "indep_sum"
    rc_f = run_dir / "abstain_recount.json"
    # files from the fixed scorer (clustered_score.py, item 15) carry abstention per event and per sample themselves
    rcfix = bool(groups) and all("abstain_sample_frac" in s and "scorer_version" in s for _, s in groups.values())
    if rcfix:
        abst_src = "indep_sum (clustered_score rcfix scorer, PREREG_DEVIATIONS item 15; same parser/definition as abstain_recount.json)"
    if rc_f.exists() and not rcfix:
        rcg = json.loads(rc_f.read_text())["groups"]
        n_over = 0
        for g, (pg, s) in groups.items():
            if g in rcg:
                s = dict(s)
                s["abstain_event_rate"] = rcg[g]["abstain_event_rate"]
                s["abstain_sample_frac"] = rcg[g]["abstain_sample_frac"]
                if s.get("per_event") is not None:
                    s["per_event"] = {e: {**v, "abstain_event_rate": rcg[g]["per_event"].get(e, v.get("abstain_event_rate")),
                                          "abstain_sample_frac": (rcg[g].get("per_event_sample_frac") or {}).get(e)}
                                      for e, v in s["per_event"].items()}
                groups[g] = (pg, s)
                n_over += 1
        abst_src = f"abstain_recount.json ({n_over} groups)"
    by_key = defaultdict(dict)  # cond|det|perturb|model -> seed -> summary
    for g, (pg, s) in groups.items():
        by_key[f"{pg['cond']}|{pg['det']}|{pg['perturb']}|{pg['model']}"][pg["seed"]] = s
    conditions = {}
    for key, by_seed in sorted(by_key.items()):
        cond, det, perturb, model = key.split("|")
        seeds = sorted(by_seed)
        entry = {"cond": cond, "det": det, "perturb": perturb, "model": model, "seeds": seeds,
                 "n_events": sorted({by_seed[s]["n_events"] for s in seeds}), "metrics": {}}
        pes = [by_seed[s].get("per_event") for s in seeds]
        for m in METRICS:
            seed_means = [(by_seed[s].get(m) or {}).get("mean") for s in seeds]
            entry["metrics"][m] = {"seed_means": seed_means, "t": t_ci(seed_means), "pooled": pooled_ci(pes, m)}
        sf = [(by_seed[s].get("abstain_sample_frac") or {}).get("mean") for s in seeds]
        entry["abstain_sample_frac"] = ({"seed_means": sf, "t": t_ci(sf), "pooled": entry["metrics"]["abstain_sample_frac"]["pooled"]}
                                        if any(v is not None for v in sf) else None)
        aurcs = [by_seed[s].get("aurc") for s in seeds]
        entry["aurc"] = {"seed_values": aurcs, "t": t_ci(aurcs)}
        curve = avg_curve([by_seed[s].get("risk_coverage") for s in seeds])
        entry["risk_coverage_avg"] = curve
        entry["risk_at_coverage"] = risk_at_coverage(curve)
        mc = [by_seed[s].get("malformed_citations") for s in seeds]
        mc = [x for x in mc if x]
        entry["malformed_citations"] = {
            "per_seed_total": [x["total"] for x in mc],
            "sum_total": int(sum(x["total"] for x in mc)),
            "sum_unparseable": int(sum(x["unparseable"] for x in mc)),
            "sum_out_of_range": int(sum(x["out_of_range"] for x in mc)),
            "sum_unsliceable": int(sum(x["unsliceable"] for x in mc)),
            "sum_observation_claims": int(sum(x["n_observation_claims"] for x in mc)),
            "n_seeds_with_counts": len(mc),
        }
        conditions[key] = entry
    # per model totals of malformed citations
    mal_by_model = defaultdict(lambda: defaultdict(int))
    for k, mr in malformed.items():
        for f in ("total", "unparseable", "out_of_range", "unsliceable", "missing_time", "n_observation_claims"):
            mal_by_model[mr["model"]][f] += mr["total"][f]
        mal_by_model[mr["model"]]["n_seeds"] += 1
        mal_by_model[mr["model"]]["scorer_exceptions"] += mr.get("scorer_exceptions", 0)
    # scaling table: table_cite+abstain, perturb none, per detector; plus table_cite
    scaling = {}
    for det in sorted({e["det"] for e in conditions.values()}):
        for cond in ("table_cite+abstain", "table_cite", "free_text+abstain", "free_text"):
            rows = []
            for key, e in conditions.items():
                if e["det"] == det and e["cond"] == cond and e["perturb"] == "none":
                    rows.append({"model": e["model"], "nominal_B": NOMINAL_B.get(e["model"]), "n_seeds": len(e["seeds"]),
                                 "claim_precision": e["metrics"]["claim_precision"]["t"],
                                 "claim_precision_pooled": e["metrics"]["claim_precision"]["pooled"],
                                 "channel_acc": e["metrics"]["channel_acc"]["t"], "iou": e["metrics"]["iou"]["t"],
                                 "direction_acc": e["metrics"]["direction_acc"]["t"],
                                 "rc_unsup": e["metrics"]["unsupported_root_cause_per_event"]["t"],
                                 "abstain": e["metrics"]["abstain_event_rate"]["t"], "aurc": e["aurc"]["t"]})
            if rows:
                rows.sort(key=lambda r: (r["nominal_B"] or 999, r["model"]))
                scaling[f"{cond}|{det}"] = rows
    # one-line text summary per detector (numbers straight from the aggregates above)
    text = {}
    for det in sorted({e["det"] for e in conditions.values()}):
        parts = []
        tc = [e for e in conditions.values() if e["det"] == det and e["cond"] == "table_cite+abstain" and e["perturb"] == "none"
              and e["metrics"]["claim_precision"]["t"]["mean"] is not None]
        if tc:
            best = max(tc, key=lambda e: e["metrics"]["claim_precision"]["t"]["mean"])
            worst = min(tc, key=lambda e: e["metrics"]["claim_precision"]["t"]["mean"])
            parts.append(f"table_cite+abstain claim precision ranges {worst['metrics']['claim_precision']['t']['mean']:.3f} ({worst['model']}) "
                         f"to {best['metrics']['claim_precision']['t']['mean']:.3f} ({best['model']}, {len(best['seeds'])} seeds)")
            rc_abs = np.mean([e["metrics"]["unsupported_root_cause_per_event"]["t"]["mean"] for e in tc])
            tn = [e for e in conditions.values() if e["det"] == det and e["cond"] == "table_cite" and e["perturb"] == "none"
                  and e["metrics"]["unsupported_root_cause_per_event"]["t"]["mean"] is not None]
            if tn:
                rc_no = np.mean([e["metrics"]["unsupported_root_cause_per_event"]["t"]["mean"] for e in tn])
                parts.append(f"unsupported root-cause claims/event {rc_no:.3f} -> {rc_abs:.3f} with the abstention instruction (model-avg)")
            au = [e["aurc"]["t"]["mean"] for e in tc if e["aurc"]["t"]["mean"] is not None]
            if au:
                parts.append(f"agreement-ranked AURC {min(au):.3f}-{max(au):.3f}")
        ft = [e for e in conditions.values() if e["det"] == det and e["cond"].startswith("free_text") and e["perturb"] == "none"
              and e["metrics"]["claim_precision"]["t"]["mean"] is not None]
        if ft:
            parts.append(f"free_text claim precision <= {max(e['metrics']['claim_precision']['t']['mean'] for e in ft):.3f}")
        text[det] = f"{det}: " + "; ".join(parts) if parts else f"{det}: no finished conditions"
    missing = {m: sorted(set(cfg_seeds) - seeds_by_model.get(m, set())) for m in cfg_models}
    return {"run": run_dir.name, "n_files": len(files), "seeds_by_model": {k: sorted(v) for k, v in seeds_by_model.items()},
            "missing_model_seeds": {k: v for k, v in missing.items() if v},
            "empty_model_seeds": empty_files,
            "abstain_source": abst_src,
            "models_all_seeds_empty": sorted(m for m in seeds_by_model
                                             if all(f"{m}|seed{s}" in empty_files for s in seeds_by_model[m])),
            "files_with_per_event": has_per_event, "conditions": conditions, "scaling": scaling,
            "malformed_by_model": {k: dict(v) for k, v in mal_by_model.items()}, "text_summary": text,
            "ci_note": "t = 95% t-interval over per-seed means (df=n_seeds-1); pooled = 95% percentile bootstrap over events of the "
                       "seed-averaged per-event metric (2000 resamples, seed 0); requires per_event blocks in indep_sum files"}


def write_md(agg: dict, path: Path):
    L = [f"# Across-seed aggregation: {agg['run']}", "",
         f"indep_sum files: {agg['n_files']}; seeds per model: {json.dumps(agg['seeds_by_model'])}"]
    if agg["missing_model_seeds"]:
        L.append(f"**Missing model x seed (not finished / not run):** {json.dumps(agg['missing_model_seeds'])}")
    if agg.get("empty_model_seeds"):
        L.append(f"**Files PRESENT but with 0 scored groups (0 parseable claims; not 'missing'):** "
                 f"{sorted(agg['empty_model_seeds'])}; models with every seed empty: {agg.get('models_all_seeds_empty')}")
    nope = [k for k, v in agg["files_with_per_event"].items() if not v and k not in agg.get("empty_model_seeds", {})]
    if nope:
        L.append(f"Files without per_event blocks (pooled CI unavailable, t-CI only): {nope}")
    L.append(f"abstain_event_rate source: {agg.get('abstain_source')} (PREREG_DEVIATIONS item 14)")
    L += ["", agg["ci_note"], "", "## One-line summaries", ""]
    for det, t in agg["text_summary"].items():
        L.append(f"- {t}")
    L += ["", "## Primary table, perturb=none (mean over seeds [t-CI] / [pooled event-bootstrap CI])", ""]
    conds = agg["conditions"]
    dets = sorted({e["det"] for e in conds.values()})
    for det in dets:
        for cond in ("free_text", "free_text+abstain", "table_cite", "table_cite+abstain"):
            rows = [e for e in conds.values() if e["det"] == det and e["cond"] == cond and e["perturb"] == "none"]
            if not rows:
                continue
            rows.sort(key=lambda e: (NOMINAL_B.get(e["model"], 999), e["model"]))
            L += [f"### {cond} | {det}", "",
                  "| model | seeds | n_ev | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | claims/ev | AURC | malformed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for e in rows:
                M = e["metrics"]
                mc = e["malformed_citations"]
                L.append(f"| {e['model']} | {len(e['seeds'])} | {'/'.join(map(str, e['n_events']))} | {fmt(M['claim_precision']['t'])} | "
                         f"{fmt(M['claim_precision']['pooled'])} | {fmt(M['channel_acc']['t'])} | {fmt(M['iou']['t'])} | "
                         f"{fmt(M['direction_acc']['t'])} | {fmt(M['unsupported_root_cause_per_event']['t'])} | "
                         f"{fmt(M['abstain_event_rate']['t'])} | {fmt(M['claims_per_event']['t'])} | {fmt(e['aurc']['t'])} | "
                         f"{mc['sum_total']}/{mc['sum_observation_claims']} |")
            L.append("")
    L += ["## Root-cause and abstention per sample, perturb=none (mean over seeds [t-CI]; PREREG_DEVIATIONS item 15)", "",
          "rc_unsup/ev = mean over events of (1/n) x #unhedged root-cause claims per sample (n = 8 samples); rc_unh_any_ev = share of "
          "events with >= 1 sample containing an unhedged root-cause claim; rc_any_smp / rc_unh_smp = share of samples with >= 1 "
          "(unhedged) root-cause claim; abst_smp = share of samples with >= 1 abstain claim; abstain_ev = share of events with >= 1.", ""]
    for det in dets:
        rows = [e for e in conds.values() if e["det"] == det and e["perturb"] == "none"]
        if not rows or all(e["metrics"]["rc_any_sample_rate"]["t"]["mean"] is None for e in rows):
            continue
        rows.sort(key=lambda e: (e["cond"], NOMINAL_B.get(e["model"], 999), e["model"]))
        L += [f"### {det}", "", "| condition | model | seeds | rc_unsup/ev t-CI | rc_unsup/ev pooled | rc_unh_any_ev | rc_unh_smp | rc_any_smp | "
              "abst_smp t-CI | abst_smp pooled | abstain_ev |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in rows:
            M = e["metrics"]
            L.append(f"| {e['cond']} | {e['model']} | {len(e['seeds'])} | {fmt(M['unsupported_root_cause_per_event']['t'])} | "
                     f"{fmt(M['unsupported_root_cause_per_event']['pooled'])} | {fmt(M['rc_unhedged_any_event']['t'])} | "
                     f"{fmt(M['rc_unhedged_sample_rate']['t'])} | {fmt(M['rc_any_sample_rate']['t'])} | {fmt(M['abstain_sample_frac']['t'])} | "
                     f"{fmt(M['abstain_sample_frac']['pooled'])} | {fmt(M['abstain_event_rate']['t'])} |")
        L.append("")
    L += ["## Perturbations (table_cite+abstain): remove / contradict vs none", ""]
    for det in dets:
        rows = [e for e in conds.values() if e["det"] == det and e["cond"] == "table_cite+abstain"]
        models = sorted({e["model"] for e in rows}, key=lambda m: (NOMINAL_B.get(m, 999), m))
        if not rows:
            continue
        L += [f"### {det}", "", "| model | perturb | seeds | claim_prec t-CI | ch_acc | IoU | dir_acc | abstain_ev | claims/ev | AURC |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            for pt in ("none", "remove", "contradict"):
                e = conds.get(f"table_cite+abstain|{det}|{pt}|{m}")
                if not e:
                    continue
                M = e["metrics"]
                L.append(f"| {m} | {pt} | {len(e['seeds'])} | {fmt(M['claim_precision']['t'])} | {fmt(M['channel_acc']['t'])} | "
                         f"{fmt(M['iou']['t'])} | {fmt(M['direction_acc']['t'])} | {fmt(M['abstain_event_rate']['t'])} | "
                         f"{fmt(M['claims_per_event']['t'])} | {fmt(e['aurc']['t'])} |")
        L.append("")
    L += ["## Risk-coverage (seed-averaged agreement-ranked curves): risk at fixed coverage, table_cite+abstain, perturb=none", ""]
    for det in dets:
        rows = [e for e in conds.values() if e["det"] == det and e["cond"] == "table_cite+abstain" and e["perturb"] == "none"]
        if not rows:
            continue
        rows.sort(key=lambda e: (NOMINAL_B.get(e["model"], 999), e["model"]))
        L += [f"### {det}", "", "| model | " + " | ".join(f"cov {c}" for c in COVERAGE_GRID) + " | AURC |",
              "|---|" + "---|" * (len(COVERAGE_GRID) + 1)]
        for e in rows:
            rc = e["risk_at_coverage"]
            L.append(f"| {e['model']} | " + " | ".join("-" if rc.get(str(c)) is None else f"{rc[str(c)]:.3f}" for c in COVERAGE_GRID)
                     + f" | {fmt(e['aurc']['t'])} |")
        L.append("")
    L += ["## Model-size scaling (nominal size from the model name; perturb=none)", ""]
    for key, rows in agg["scaling"].items():
        L += [f"### {key}", "", "| model | nominal B | seeds | claim_prec t-CI | claim_prec pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['model']} | {r['nominal_B']} | {r['n_seeds']} | {fmt(r['claim_precision'])} | {fmt(r['claim_precision_pooled'])} | "
                     f"{fmt(r['channel_acc'])} | {fmt(r['iou'])} | {fmt(r['direction_acc'])} | {fmt(r['rc_unsup'])} | {fmt(r['abstain'])} | {fmt(r['aurc'])} |")
        L.append("")
    L += ["## Malformed citations per model (claim level, all samples, summed over available seeds)", "",
          "| model | seeds | obs claims | malformed | unparseable | out_of_range | unsliceable | missing_time | scorer_exc |", "|---|---|---|---|---|---|---|---|---|"]
    for m, v in sorted(agg["malformed_by_model"].items(), key=lambda kv: (NOMINAL_B.get(kv[0], 999), kv[0])):
        L.append(f"| {m} | {v['n_seeds']} | {v['n_observation_claims']} | {v['total']} | {v['unparseable']} | {v['out_of_range']} | "
                 f"{v['unsliceable']} | {v['missing_time']} | {v['scorer_exceptions']} |")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prefix", default="seed_agg")
    args = ap.parse_args()
    run_dir = Path(args.run)
    agg = aggregate(run_dir)
    json.dump(agg, open(run_dir / f"{args.prefix}.json", "w"), indent=1, default=str)
    write_md(agg, run_dir / f"{args.prefix}.md")
    print(f"wrote {run_dir / (args.prefix + '.json')} and .md; files={agg['n_files']} missing={agg['missing_model_seeds']} "
          f"present_but_empty={sorted(agg['empty_model_seeds'])}")
    for t in agg["text_summary"].values():
        print(t)


if __name__ == "__main__":
    main()
