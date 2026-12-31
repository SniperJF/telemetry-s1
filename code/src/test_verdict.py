"""Frozen decision rule of TEST_PREREG.md (revised rule + original dev kill-test rule), CPU only, files only.

Reads indep_sum_<model>_seed<k>.json (per_event blocks, clustered_score rcfix scorer) from one or more PROMPTED run dirs
(free_text / table_cite +/- abstain) and LORA run dirs (table_cite +/- abstain), and events_used.json (dataset per event).
Writes <out>/<PREFIX>_VERDICT.md + <prefix>_verdict.json. Works identically on DEV (scale run + LoRA v2 run) and on the
locked TEST outputs; it never generates or rescores anything.

Paired event bootstrap = lora_summary.paired_boot exactly: per event, average the metric over the seeds where it is finite,
difference on events common to both conditions, B = 2000 resamples of events with replacement, numpy default_rng(0),
percentile 2.5/97.5. One-sided bootstrap p (for Holm) = (1 + #{draws <= 0}) / (B + 1) for an expected-positive difference.

usage (test): python src/test_verdict.py --prompted runs/<ts>_test/prompted --lora runs/<ts>_test/lora \
                 --events runs/<ts>_test/windows/events_used.json --out runs/<ts>_test --prefix TEST
usage (dev):  python src/test_verdict.py --prompted runs/20261115_055836_scale:lstm_telemanom=lstm_static [runs/<ndt dev>] \
                 --lora runs/20261116_082056_lora_v2:lstm_telemanom=lstm_static [...] \
                 --events runs/20261115_051645_run2_dev/events_used.json --out <dir> --prefix DEV
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from aggregate_seeds import aggregate, t_ci  # noqa: E402
from lora_summary import paired_boot, N_BOOT, BOOT_SEED  # noqa: E402

PRIMARY_PROMPTED = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]
LORA_BASE = {"Qwen2.5-3B-Instruct-lora-sft-v2": "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct-lora-sft-v2": "Qwen2.5-7B-Instruct"}
SECONDARY_PROMPTED = ["Qwen3-8B", "Qwen2.5-14B-Instruct", "Qwen3-14B", "Qwen2.5-32B-Instruct"]
DETS = ["oracle", "robust_z", "lstm_telemanom"]
REAL_DETS = ["robust_z", "lstm_telemanom"]
CONDS = ["free_text", "free_text+abstain", "table_cite", "table_cite+abstain"]
ALPHA_ONE_SIDED = 0.025  # = two-sided 95% CI lower bound > 0
TABLE_METRICS = ["claim_precision", "unsupported_root_cause_per_event", "abstain_sample_frac", "abstain_event_rate",
                 "channel_acc", "iou", "direction_acc", "claims_per_event", "rc_unhedged_any_event"]


def spec(s):
    """'dir[:old=new,...]' -> (Path, {old: new})"""
    if ":" in s and "=" in s.split(":", 1)[1]:
        d, r = s.split(":", 1)
        return Path(d), dict(kv.split("=") for kv in r.split(","))
    return Path(s), {}


def load_dirs(specs):
    """-> per_event[(cond, det, perturb, model)][seed] = {eid: {...}}, agg_conditions[(cond, det, perturb, model)] = entry"""
    pe = defaultdict(dict)
    conds = {}
    sources = []
    for s in specs:
        d, ren = spec(s)
        sources.append({"dir": str(d), "rename_det": ren})
        for f in sorted(d.glob("indep_sum_*_seed*.json")):
            m = re.match(r"indep_sum_(.+)_seed(\d+)\.json$", f.name)
            model, seed = m.group(1), int(m.group(2))
            for g, summ in json.loads(f.read_text()).items():
                parts = g.split("|")
                if len(parts) != 5:
                    continue
                cond, det, pert = parts[0], ren.get(parts[1], parts[1]), parts[2]
                key = (cond, det, pert, model)
                if seed in pe[key]:
                    raise SystemExit(f"duplicate group {key} seed {seed} from {d}")
                pe[key][seed] = summ.get("per_event") or {}
        agg = aggregate(d)
        for k, e in agg["conditions"].items():
            det = ren.get(e["det"], e["det"])
            conds[(e["cond"], det, e["perturb"], e["model"])] = {**e, "det": det, "source": str(d)}
    return pe, conds, sources


def boot_draws(pe_l, pe_b, metric, subset=None):
    """Replicates lora_summary.paired_boot (same RNG use) and also returns the draws."""
    def avg(pes):
        acc = defaultdict(list)
        for p in pes:
            for eid, dd in p.items():
                v = dd.get(metric)
                if v is not None and np.isfinite(v):
                    acc[eid].append(float(v))
        return {e: float(np.mean(v)) for e, v in acc.items() if v}
    if not pe_l or not pe_b:
        return None, None
    a, b = avg(pe_l), avg(pe_b)
    common = sorted(set(a) & set(b))
    if subset is not None:
        common = [e for e in common if e in subset]
    if not common:
        return None, None
    d = np.array([a[e] - b[e] for e in common])
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    return ({"mean": float(d.mean()), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)),
             "n": len(common)}, draws)


def p_one_sided(draws, sign=+1):
    if draws is None:
        return None
    bad = int(np.sum(draws <= 0)) if sign > 0 else int(np.sum(draws >= 0))
    return (1 + bad) / (len(draws) + 1)


def holm(pvals: dict, alpha=ALPHA_ONE_SIDED):
    """pvals: {cell: p or None}. Returns {cell: {p, p_holm, reject}} (None p -> not tested)."""
    items = sorted([(p, k) for k, p in pvals.items() if p is not None])
    m = len(items)
    out = {k: {"p": None, "p_holm": None, "reject": None} for k, p in pvals.items() if p is None}
    running = 0.0
    stop = False
    for i, (p, k) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        rej = (not stop) and p <= alpha / (m - i)
        if not rej:
            stop = True
        out[k] = {"p": p, "p_holm": running, "reject": bool(rej)}
    return out


def seeds_list(d):
    return [d[s] for s in sorted(d)]


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def ci_s(c):
    if not c:
        return "-"
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] (n={c['n']})"


def met_s(e, m):
    if not e:
        return "-"
    mm = e["metrics"].get(m) or {}
    p = mm.get("pooled") or {}
    t = mm.get("t") or {}
    if p.get("mean") is None:
        return "-"
    return f"{p['mean']:.3f} [{f3(p.get('lo'))}, {f3(p.get('hi'))}]" + (f" t[{f3(t.get('lo'))}, {f3(t.get('hi'))}]" if t.get("lo") is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompted", nargs="+", required=True)
    ap.add_argument("--lora", nargs="*", default=[])
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="TEST")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pe, conds, sources = load_dirs(args.prompted + list(args.lora))
    events = json.loads(Path(args.events).read_text())
    split = sorted({str(e.get("split")) for e in events})
    ds_of = {e["event_id"]: e.get("dataset") for e in events}
    subsets = {"all": None, "esa_adb": {e for e, d in ds_of.items() if d == "esa_adb"},
               "synthetic": {e for e, d in ds_of.items() if d == "synthetic"}}
    models_present = sorted({k[3] for k in pe})
    now = datetime.now(timezone.utc)
    R = {"generated_utc": now.isoformat(), "split": split, "sources": sources, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
         "alpha_one_sided": ALPHA_ONE_SIDED, "models_present": models_present, "cells": {}, "lora_vs_prompted": {},
         "rc_reduction": {}, "original_rule": {}, "line_verdict": {}, "holm": {}, "metrics_table": {}}

    def g(cond, det, model, pert="none"):
        return pe.get((cond, det, pert, model))

    # ---------------- PRIMARY rule: precision(tc+abs, det) - precision(free_text) LB > 0, per (model, det)
    for model in PRIMARY_PROMPTED + SECONDARY_PROMPTED + list(LORA_BASE):
        base_model = LORA_BASE.get(model, model)
        ft = g("free_text", "oracle", base_model)  # detector-independent free_text, stored under the oracle label
        for det in DETS:
            tc = g("table_cite+abstain", det, model)
            key = f"{model}|{det}"
            cell = {"model": model, "det": det, "role": ("primary" if model in PRIMARY_PROMPTED or model in LORA_BASE else "secondary"),
                    "baseline": f"free_text|oracle-label|{base_model}", "available": bool(tc and ft)}
            if tc and ft:
                for sub, ss in subsets.items():
                    ci, dr = boot_draws(seeds_list(tc), seeds_list(ft), "claim_precision", ss)
                    cell[f"diff_{sub}"] = ci
                    if sub == "all":
                        cell["p_one_sided"] = p_one_sided(dr, +1)
                        cell["pass"] = bool(ci and ci["lo"] > 0)
                        # sanity: identical to lora_summary.paired_boot
                        chk = paired_boot(seeds_list(tc), seeds_list(ft), "claim_precision")
                        cell["paired_boot_check"] = bool(chk and ci and abs(chk["lo"] - ci["lo"]) < 1e-12 and abs(chk["hi"] - ci["hi"]) < 1e-12)
                # t-CI over per-seed differences (reported only)
                seeds = sorted(set(tc) & set(ft))
                dif = []
                for s in seeds:
                    a = [v.get("claim_precision") for v in tc[s].values() if v.get("claim_precision") is not None]
                    b = [v.get("claim_precision") for v in ft[s].values() if v.get("claim_precision") is not None]
                    if a and b:
                        dif.append(float(np.mean(a)) - float(np.mean(b)))
                cell["t_ci_seed_diff"] = t_ci(dif)
            R["cells"][key] = cell

    # ---------------- unsupported root-cause reduction, only where free_text rc_unsup on this split > 0
    for model in PRIMARY_PROMPTED + SECONDARY_PROMPTED + list(LORA_BASE):
        base_model = LORA_BASE.get(model, model)
        ft = g("free_text", "oracle", base_model)
        ftc = conds.get(("free_text", "oracle", "none", base_model))
        ft_rate = ((ftc or {}).get("metrics", {}).get("unsupported_root_cause_per_event", {}).get("pooled") or {}).get("mean")
        for det in DETS:
            tc = g("table_cite+abstain", det, model)
            key = f"{model}|{det}"
            c = {"free_text_rc_unsup_per_event": ft_rate, "applicable": bool(ft_rate is not None and ft_rate > 0)}
            if tc and ft:
                ci, dr = boot_draws(seeds_list(tc), seeds_list(ft), "unsupported_root_cause_per_event")
                c["diff_tcabs_minus_ft"] = ci
                c["p_one_sided"] = p_one_sided(dr, -1) if c["applicable"] else None
                c["pass"] = (bool(ci and ci["hi"] < 0) if c["applicable"] else None)
                c["status"] = ("PASS" if c["pass"] else "FAIL") if c["applicable"] else "not applicable (free_text rc_unsup/ev = 0)"
            else:
                c["status"] = "missing"
            R["rc_reduction"][key] = c

    # ---------------- LoRA v2 tc+abs - prompted tc+abs (secondary)
    for lm, bm in LORA_BASE.items():
        for det in DETS:
            a, b = g("table_cite+abstain", det, lm), g("table_cite+abstain", det, bm)
            key = f"{lm}|{det}"
            c = {"lora": lm, "base": bm, "det": det, "available": bool(a and b)}
            if a and b:
                ci, dr = boot_draws(seeds_list(a), seeds_list(b), "claim_precision")
                c.update({"diff": ci, "p_one_sided": p_one_sided(dr, +1), "pass": bool(ci and ci["lo"] > 0)})
                for m2, sg in (("unsupported_root_cause_per_event", -1), ("abstain_sample_frac", +1), ("channel_acc", +1), ("iou", +1)):
                    ci2, _ = boot_draws(seeds_list(a), seeds_list(b), m2)
                    c[f"diff_{m2}"] = ci2
            R["lora_vs_prompted"][key] = c

    # ---------------- line-level verdict (frozen): every PRIMARY model passes under oracle AND under >= 1 real detector
    def line(models):
        per = {}
        for m in models:
            cs = {d: R["cells"].get(f"{m}|{d}", {}) for d in DETS}
            avail = all(cs[d].get("available") for d in DETS)
            ok = bool(cs["oracle"].get("pass")) and any(cs[d].get("pass") for d in REAL_DETS)
            per[m] = {"oracle": cs["oracle"].get("pass"), **{d: cs[d].get("pass") for d in REAL_DETS},
                      "all_cells_available": avail, "pass": ok}
        missing = [m for m in models if not per[m]["all_cells_available"]]
        verdict = "INCOMPLETE" if missing else ("PASS" if all(v["pass"] for v in per.values()) else "FAIL")
        return {"verdict": verdict, "per_model": per, "missing": missing}
    R["line_verdict"]["primary"] = line(PRIMARY_PROMPTED + list(LORA_BASE))
    R["line_verdict"]["primary_prompted_only"] = line(PRIMARY_PROMPTED)
    R["line_verdict"]["secondary_reported"] = line([m for m in SECONDARY_PROMPTED])

    # ---------------- Holm (secondary reporting)
    R["holm"]["primary_rule_all_cells"] = holm({k: c.get("p_one_sided") for k, c in R["cells"].items() if c.get("available")})
    R["holm"]["lora_vs_prompted"] = holm({k: c.get("p_one_sided") for k, c in R["lora_vs_prompted"].items() if c.get("available")})
    R["holm"]["rc_reduction_applicable"] = holm({k: c.get("p_one_sided") for k, c in R["rc_reduction"].items() if c.get("applicable")})

    # ---------------- ORIGINAL dev kill-test rule on this split (transparency): per detector, PASS iff for EVERY prompted
    # model both precision diff LB > 0 and rc_unsup diff UB < 0 (no applicability exemption)
    for det in DETS:
        per = {}
        for m in PRIMARY_PROMPTED + SECONDARY_PROMPTED:
            c = R["cells"].get(f"{m}|{det}", {})
            rc = R["rc_reduction"].get(f"{m}|{det}", {}).get("diff_tcabs_minus_ft")
            if not c.get("available"):
                per[m] = {"available": False}
                continue
            per[m] = {"available": True, "precision_ok": bool(c.get("pass")), "rc_ok": bool(rc and rc["hi"] < 0)}
        avail = [v for v in per.values() if v.get("available")]
        R["original_rule"][det] = {"per_model": per, "n_models": len(avail),
                                   "verdict": ("PASS" if avail and all(v["precision_ok"] and v["rc_ok"] for v in avail) else "FAIL")
                                   if len(avail) == len(per) else "INCOMPLETE"}

    # ---------------- metrics table (perturb = none + perturbations)
    for (cond, det, pert, model), e in sorted(conds.items()):
        mc = e.get("malformed_citations") or {}
        R["metrics_table"][f"{cond}|{det}|{pert}|{model}"] = {
            "cond": cond, "det": det, "perturb": pert, "model": model, "seeds": e["seeds"], "n_events": e["n_events"],
            **{m: {"pooled": (e["metrics"].get(m) or {}).get("pooled"), "t": (e["metrics"].get(m) or {}).get("t")} for m in TABLE_METRICS},
            "aurc": e["aurc"]["t"], "risk_coverage_avg": e.get("risk_coverage_avg"),
            "malformed_rate": (mc.get("sum_total", 0) / mc["sum_observation_claims"]) if mc.get("sum_observation_claims") else None,
            "malformed_total": mc.get("sum_total"), "observation_claims": mc.get("sum_observation_claims")}

    pfx = args.prefix.upper()
    (out / f"{pfx.lower()}_verdict.json").write_text(json.dumps(R, indent=1, default=str))
    write_md(R, out / f"{pfx}_VERDICT.md", pfx, now)
    print((out / f"{pfx}_VERDICT.md").read_text()[:6000])


def write_md(R, path, pfx, now):
    L = [f"# {pfx} verdict (frozen rule of TEST_PREREG.md)", "",
         f"Generated {now.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M %Z')} by src/test_verdict.py from files only. "
         f"Split(s) in events file: {R['split']}. Sources: " + "; ".join(f"{s['dir']}" + (f" (det renamed {s['rename_det']})" if s['rename_det'] else "") for s in R["sources"]), "",
         f"Paired event bootstrap: per event seed-averaged, common events, B={R['n_boot']}, numpy default_rng({R['boot_seed']}), "
         "percentile 95% CI. Reported as-is, including FAILs.", "",
         "## Line-level verdict (PRIMARY)", "",
         f"**{R['line_verdict']['primary']['verdict']}** -- rule: every PRIMARY model (Qwen2.5-3B/7B prompted and their LoRA v2) has "
         "LB95[claim precision(table_cite+abstain) - claim precision(free_text)] > 0 under the oracle detector AND under at least one "
         "real detector (robust_z or lstm_telemanom). LoRA v2 cells use the base model's prompted free_text as baseline.", "",
         "| model | oracle | robust_z | lstm_telemanom | model passes |", "|---|---|---|---|---|"]
    for m, v in R["line_verdict"]["primary"]["per_model"].items():
        L.append(f"| {m} | {v['oracle']} | {v.get('robust_z')} | {v.get('lstm_telemanom')} | **{v['pass']}** |")
    if R["line_verdict"]["primary"]["missing"]:
        L.append(f"\nmissing cells for: {R['line_verdict']['primary']['missing']}")
    L += ["", f"Prompted-only primary line: **{R['line_verdict']['primary_prompted_only']['verdict']}**; "
          f"secondary models, same rule (reported, not part of the verdict): **{R['line_verdict']['secondary_reported']['verdict']}**", "",
          "## Primary rule per (model, detector): claim precision difference table_cite+abstain - free_text", "",
          "| model | role | det | diff all [95% CI] | pass (LB>0) | p1 | Holm p | Holm reject | ESA only | synthetic only | t-CI over seed diffs |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    H = R["holm"]["primary_rule_all_cells"]
    for k, c in R["cells"].items():
        if not c.get("available"):
            L.append(f"| {c['model']} | {c['role']} | {c['det']} | missing | - | - | - | - | - | - | - |")
            continue
        h = H.get(k, {})
        t = c.get("t_ci_seed_diff") or {}
        L.append(f"| {c['model']} | {c['role']} | {c['det']} | {ci_s(c.get('diff_all'))} | **{'PASS' if c['pass'] else 'FAIL'}** | "
                 f"{f3(c.get('p_one_sided'))} | {f3(h.get('p_holm'))} | {h.get('reject')} | {ci_s(c.get('diff_esa_adb'))} | "
                 f"{ci_s(c.get('diff_synthetic'))} | {f3(t.get('mean'))} [{f3(t.get('lo'))}, {f3(t.get('hi'))}] |")
    L += ["", "## Unsupported root-cause claims per event per sample: table_cite+abstain - free_text (scored only where free_text > 0)", "",
          "| model | det | free_text rc_unsup/ev | diff [95% CI] | status | Holm p |", "|---|---|---|---|---|---|"]
    H2 = R["holm"]["rc_reduction_applicable"]
    for k, c in R["rc_reduction"].items():
        m, d = k.split("|")
        L.append(f"| {m} | {d} | {f3(c.get('free_text_rc_unsup_per_event'))} | {ci_s(c.get('diff_tcabs_minus_ft'))} | {c['status']} | "
                 f"{f3(H2.get(k, {}).get('p_holm'))} |")
    L += ["", "## LoRA v2 table_cite+abstain - prompted table_cite+abstain (secondary)", "",
          "| LoRA | det | claim prec diff | pass | Holm p | rc_unsup diff | abstain smp diff | channel acc diff | IoU diff |",
          "|---|---|---|---|---|---|---|---|---|"]
    H3 = R["holm"]["lora_vs_prompted"]
    for k, c in R["lora_vs_prompted"].items():
        if not c.get("available"):
            L.append(f"| {c['lora']} | {c['det']} | missing | | | | | | |")
            continue
        L.append(f"| {c['lora']} | {c['det']} | {ci_s(c['diff'])} | **{'PASS' if c['pass'] else 'FAIL'}** | {f3(H3.get(k, {}).get('p_holm'))} | "
                 f"{ci_s(c.get('diff_unsupported_root_cause_per_event'))} | {ci_s(c.get('diff_abstain_sample_frac'))} | "
                 f"{ci_s(c.get('diff_channel_acc'))} | {ci_s(c.get('diff_iou'))} |")
    L += ["", "## ORIGINAL dev kill-test rule applied to this split (transparency)", "",
          "Per detector PASS iff for every prompted model: precision diff LB > 0 AND rc_unsup diff UB < 0 (no applicability exemption).", "",
          "| det | verdict | models failing (precision / rc) |", "|---|---|---|"]
    for d, v in R["original_rule"].items():
        fails = [f"{m} ({'P' if not x.get('precision_ok') else ''}{'R' if not x.get('rc_ok') else ''})" for m, x in v["per_model"].items()
                 if x.get("available") and not (x["precision_ok"] and x["rc_ok"])]
        L.append(f"| {d} | **{v['verdict']}** | {', '.join(fails) or '-'} |")
    L += ["", "## Metrics per model x detector x condition (perturb=none): pooled event-bootstrap mean [95% CI] (t-CI over seeds)", "",
          "| model | det | cond | claim prec | rc_unsup/ev | abstain smp | abstain ev | channel acc | IoU | dir acc | AURC (t) | malformed rate |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in R["metrics_table"].items():
        if e["perturb"] != "none":
            continue
        def ms(m):
            p = (e[m] or {}).get("pooled") or {}
            return "-" if p.get("mean") is None else f"{p['mean']:.3f} [{f3(p.get('lo'))}, {f3(p.get('hi'))}]"
        a = e.get("aurc") or {}
        L.append(f"| {e['model']} | {e['det']} | {e['cond']} | {ms('claim_precision')} | {ms('unsupported_root_cause_per_event')} | "
                 f"{ms('abstain_sample_frac')} | {ms('abstain_event_rate')} | {ms('channel_acc')} | {ms('iou')} | {ms('direction_acc')} | "
                 f"{f3(a.get('mean'))} | {f3(e.get('malformed_rate'))} |")
    L += ["", "## Perturbations (REMOVE / CONTRADICT on table_cite+abstain): claim precision and claims/event", "",
          "| model | det | perturb | claim prec | claims/ev | abstain smp |", "|---|---|---|---|---|---|"]
    for k, e in R["metrics_table"].items():
        if e["perturb"] == "none":
            continue
        def ms(m):
            p = (e[m] or {}).get("pooled") or {}
            return "-" if p.get("mean") is None else f"{p['mean']:.3f} [{f3(p.get('lo'))}, {f3(p.get('hi'))}]"
        L.append(f"| {e['model']} | {e['det']} | {e['perturb']} | {ms('claim_precision')} | {ms('claims_per_event')} | {ms('abstain_sample_frac')} |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
