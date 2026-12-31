"""Kill test (CPU, files only): does table_cite+abstain beat the unconstrained free_text explainer?

Reads <run>/seed_agg.json (aggregate_seeds.py output; abstention from abstain_recount.json, PREREG_DEVIATIONS item 14),
<run>/indep_sum_<model>_seed<k>.json per_event blocks (paired event bootstrap), and H200_HOURS.log. No GPU, no
rescoring of claims, never touches the locked test split. Writes <run>/KILL_TEST.md and <run>/kill_test.json.

usage: python src/kill_test.py --run runs/20261115_055836_scale
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from aggregate_seeds import t_ci, fmt, NOMINAL_B  # noqa: E402
from lora_summary import paired_boot  # noqa: E402

CONDS = ["free_text", "free_text+abstain", "table_cite", "table_cite+abstain"]
DETS = ["oracle", "robust_z", "lstm_telemanom"]
PRIMARY = [("claim_precision", +1, "claim precision"), ("unsupported_root_cause_per_event", -1, "unsupported root-cause claims/event")]
SECONDARY = [("rc_unhedged_any_event", -1, "events with >=1 unhedged rc sample"), ("rc_any_sample_rate", -1, "samples with any rc claim"),
             ("abstain_sample_frac", +1, "samples with an abstain claim")]
LOCALISATION = [("channel_acc", +1, "channel acc"), ("iou", +1, "interval IoU"), ("direction_acc", +1, "direction acc")]


def h200_total():
    tot, n = 0.0, 0
    for line in (ROOT / "H200_HOURS.log").read_text().splitlines():
        m = re.search(r"\t([0-9.]+)h\t", line)
        if m:
            tot += float(m.group(1)); n += 1
    return tot, n


def load_per_event(run: Path):
    pe = {}
    for f in sorted(run.glob("indep_sum_*_seed*.json")):
        for g, s in json.loads(f.read_text()).items():
            pe[g] = s.get("per_event")
    return pe


def f3(d):
    return fmt(d) if d else "-"


def excludes(ci, sign):
    """True if the CI lies strictly on the favourable side of 0 (sign +1: > 0, -1: < 0)."""
    if not ci or ci.get("lo") is None or ci.get("hi") is None:
        return None
    return ci["lo"] > 0 if sign > 0 else ci["hi"] < 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    agg = json.loads((run / "seed_agg.json").read_text())
    C = agg["conditions"]
    pe = load_per_event(run)
    rcfix = "rcfix" in str(agg.get("abstain_source") or "")
    models = sorted({e["model"] for e in C.values()}, key=lambda m: (NOMINAL_B.get(m, 999), m))
    have = {(e["cond"], e["det"]) for e in C.values() if e["perturb"] == "none"}
    now = datetime.now(timezone.utc)
    tot_h, n_jobs = h200_total()
    res = {"run": run.name, "generated_utc": now.isoformat(), "abstain_source": agg.get("abstain_source"), "rows": [], "verdict": {}}

    L = [f"# Kill test: table_cite+abstain vs unconstrained free_text explainer ({run.name})", "",
         f"Generated {now.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M %Z')} by src/kill_test.py from files only "
         f"(seed_agg.json, indep_sum_*_seed*.json per_event blocks, H200_HOURS.log). DEV split only "
         "(223 events); the locked test split was never loaded. No new generations. "
         + ("**Re-issued after the clustered-scorer fix (PREREG_DEVIATIONS item 15)**: every raw output was rescored on CPU with "
            "src/clustered_score.py (src/rescore_rcfix.py); the pre-fix version of this file is KILL_TEST.pre_rcfix.md and the "
            "pre-fix summaries are in backup_pre_rcfix/." if rcfix else "No claim was rescored for this file."), "",
         "## Question", "",
         "Does the evidence-table + citation + abstention-instruction condition (table_cite+abstain) beat the unconstrained "
         "free-text explainer (free_text: no evidence table, no citation requirement, no abstention instruction) on "
         "(a) cause accuracy and (b) false/unsupported claims?", "",
         "## What the scorer can and cannot measure", "",
         "- **There is no direct root-cause / cause-accuracy metric.** The public labels the independent scorer uses "
         "(ESA-ADB per-channel anomaly intervals + category, and the synthetic generators' injected channel/time/type) carry "
         "**no physical cause**, so a stated cause (e.g. heater failure) can never be scored as correct. (a) can therefore only "
         "be answered through proxies:",
         ("  - `unsupported_root_cause_per_event` (rc_unsup/ev, PRIMARY, item 15 definition): per event, the number of "
          "root_cause_hypothesis claims NOT marked hedged (hypothesis-with-abstention) in each of the 8 samples, averaged over "
          "the 8 samples (an unparseable sample counts 0), then averaged over events -- every such claim is unsupported by "
          "construction (closest metric to 'false cause claims'). Secondary: share of events where >= 1 sample has an unhedged "
          "root-cause claim (rc_unh_any_ev) and share of samples with any root-cause claim, hedged or not (rc_any_smp). "
          "**Before the item-15 fix this column was ~1/223 for every group by construction** (claims of all events were "
          "clustered together and one representative kept per group)." if rcfix else
          "  - `unsupported_root_cause_per_event` (rc_unsup/ev): number of root_cause_hypothesis claims per event that are not "
          "marked as hypothesis-with-abstention -- every such claim is unsupported by construction (closest metric to "
          "'false cause claims');"),
         "  - `claim_precision`: fraction of eligible claims (observation / temporal_relation / root-cause) that the "
         "independent scorer marks fully correct against gold labels + raw signal (the false-claim metric for (b)); claims are "
         "clustered per event x key over the 8 samples (one representative each); unhedged root-cause clusters are eligible and "
         "incorrect, hedged ones and abstain claims are not eligible;",
         "  - `channel_acc`, interval `IoU`, `direction_acc`: what/where/when localisation accuracy of observation claims "
         "(reported below as the closest thing to 'cause accuracy' -- they score *which channel, when, which direction*, "
         "not *why*).",
         ("- Abstention rate (abstain_ev) = fraction of events where at least one of the 8 samples contains an `abstain` claim; "
          "'abst smp' = per-sample abstain share = per event, share of the 8 samples containing an abstain claim, averaged over "
          f"events. Source: {agg.get('abstain_source')} (identical per event to abstain_recount.json, checked by "
          "rescore_rcfix.py)." if rcfix else
          "- Abstention rate = fraction of events where at least one of the 8 samples contains an `abstain` claim. **The "
          "abstain_event_rate stored in this run's indep_sum files is 0 by construction** (run_scale.summarise_clustered "
          "skipped abstain claims; fixed 2026-11-16, PREREG_DEVIATIONS item 14). The values below are the recount from the raw "
          f"outputs (source: {agg.get('abstain_source')}). 'abst smp' = share of samples containing an abstain claim."),
         "- AURC: area under the agreement-ranked (8-sample self-consistency) risk-coverage curve, lower is better; only a "
         "t-CI over seeds exists (AURC has no per-event decomposition, so no pooled event-bootstrap CI).", "",
         "## Decision rule (stated before reading the numbers)", "",
         "For each detector: **PASS** iff, for **every** model, the 95% CI of the difference (table_cite+abstain minus "
         "free_text, perturb=none) excludes 0 in the favourable direction for **both** claim precision (difference > 0) and "
         "unsupported root-cause claims/event (difference < 0). The CI used for the verdict is the **paired event bootstrap** "
         "(per event, average each condition over the 3 seeds, difference on common events, 2000 resamples, seed 0), because "
         "event sampling is the dominant source of variance; the t-CI over the 3 per-seed differences is reported alongside and "
         "the verdict under it is also given (with 3 seeds and near-identical seed means it can be degenerate, e.g. zero width). "
         "Where a detector has no free_text group of its own, the detector-independent free_text output (stored under the "
         "oracle label) is the baseline (see next section).", ""]
    ft_dets = sorted({d for c, d in have if c.startswith("free_text")})
    L += ["## Coverage of conditions", "",
          f"- free_text and free_text+abstain exist only under detector label(s): **{', '.join(ft_dets) or 'none'}**. The free-text "
          "prompt contains a rendered raw telemetry window (40 points/channel) and **no detector output**, so run_scale.py "
          "generates it once per event and stores it under the first detector label (oracle); it is detector-independent. "
          "table_cite and table_cite+abstain exist for: "
          f"{', '.join(sorted({d for c, d in have if c.startswith('table_cite')}))}.",
          "- Therefore, for robust_z and lstm_telemanom the verdict compares their table_cite+abstain against that same "
          "detector-independent free_text output (marked 'baseline = free_text|oracle label'). Paired differences use the "
          "events common to both groups (table_cite prompts are only built for events where the detector produced >= 1 row).", ""]
    # Main table
    L += ["## Per model x detector x condition (perturb=none): mean over 3 seeds [95% t-CI] / pooled [95% event-bootstrap CI]", ""]
    for det in DETS:
        L += [f"### detector = {det}", "",
              "| model | condition | seeds | claim_prec t-CI | claim_prec pooled | rc_unsup/ev t-CI | rc_unsup/ev pooled | abstain t-CI | abstain pooled | abst smp t-CI | AURC t-CI |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            for cond in CONDS:
                e = C.get(f"{cond}|{det}|none|{m}")
                if not e:
                    L.append(f"| {m} | {cond} | 0 | not run for this detector | | | | | | | |")
                    continue
                M = e["metrics"]
                sf = (e.get("abstain_sample_frac") or {}).get("t")
                L.append(f"| {m} | {cond} | {len(e['seeds'])} | {f3(M['claim_precision']['t'])} | {f3(M['claim_precision']['pooled'])} | "
                         f"{f3(M['unsupported_root_cause_per_event']['t'])} | {f3(M['unsupported_root_cause_per_event']['pooled'])} | "
                         f"{f3(M['abstain_event_rate']['t'])} | {f3(M['abstain_event_rate']['pooled'])} | {f3(sf)} | {f3(e['aurc']['t'])} |")
                res["rows"].append({"det": det, "model": m, "cond": cond, "seeds": e["seeds"],
                                    "claim_precision": M["claim_precision"], "unsupported_root_cause_per_event": M["unsupported_root_cause_per_event"],
                                    "abstain_event_rate": M["abstain_event_rate"], "abstain_sample_frac": sf, "aurc": e["aurc"]["t"]})
        L.append("")
    # Verdict table
    L += ["## Verdict: difference table_cite+abstain minus free_text (perturb=none)", "",
          "Favourable direction: claim precision diff > 0; rc_unsup/ev diff < 0. 'ok' = paired event-bootstrap CI excludes 0 in "
          "the favourable direction.", ""]
    verdict_lines = []
    for det in DETS:
        bdet = det if ("free_text", det) in have else ("oracle" if ("free_text", "oracle") in have else None)
        if bdet is None:
            L += [f"### {det}: N/A -- no free_text condition available", ""]
            res["verdict"][det] = {"verdict": "N/A", "reason": "no free_text condition"}
            verdict_lines.append(f"- **{det}: N/A** (no free_text baseline)")
            continue
        borrowed = bdet != det
        L += [f"### {det}" + (" (baseline = free_text|oracle label, detector-independent prompt)" if borrowed else ""), "",
              "| model | metric | table_cite+abstain | free_text | diff t-CI (3 seeds) | diff paired event-boot | ok (boot) | ok (t) |",
              "|---|---|---|---|---|---|---|---|"]
        all_boot, all_t, per_model = True, True, {}
        for m in models:
            a, b = C.get(f"table_cite+abstain|{det}|none|{m}"), C.get(f"free_text|{bdet}|none|{m}")
            if not a or not b:
                all_boot = all_t = False
                L.append(f"| {m} | - | missing | missing | - | - | no | no |")
                continue
            per_model[m] = {}
            for metric, sign, lab in PRIMARY + LOCALISATION:
                sa = dict(zip(a["seeds"], a["metrics"][metric]["seed_means"]))
                sb = dict(zip(b["seeds"], b["metrics"][metric]["seed_means"]))
                dt = t_ci([sa[s] - sb[s] for s in sorted(set(sa) & set(sb)) if sa[s] is not None and sb[s] is not None])
                ga = [pe.get(f"table_cite+abstain|{det}|none|{m}|seed{s}") for s in a["seeds"]]
                gb = [pe.get(f"free_text|{bdet}|none|{m}|seed{s}") for s in b["seeds"]]
                pbt = paired_boot(ga, gb, metric)
                ok_b, ok_t = excludes(pbt, sign), excludes(dt, sign)
                per_model[m][metric] = {"tc_abs": a["metrics"][metric]["t"], "free_text": b["metrics"][metric]["t"],
                                        "diff_t": dt, "diff_paired_boot": pbt, "ok_boot": ok_b, "ok_t": ok_t}
                primary = metric in [p[0] for p in PRIMARY]
                if primary:
                    all_boot &= bool(ok_b)
                    all_t &= bool(ok_t)
                tag = "" if primary else " (info)"
                L.append(f"| {m} | {lab}{tag} | {f3(a['metrics'][metric]['t'])} | {f3(b['metrics'][metric]['t'])} | {f3(dt)} | "
                         f"{f3(pbt)} | {'yes' if ok_b else ('no' if ok_b is not None else '-')} | {'yes' if ok_t else ('no' if ok_t is not None else '-')} |")
        L.append("")
        v = "PASS" if all_boot else "FAIL"
        fails = sorted({(m, met) for m, d in per_model.items() for met, r in d.items()
                        if met in [p[0] for p in PRIMARY] and not r["ok_boot"]})
        res["verdict"][det] = {"verdict": v, "verdict_under_t_ci": "PASS" if all_t else "FAIL", "baseline_label": f"free_text|{bdet}",
                               "per_model": per_model,
                               "failing_model_metric_pairs": fails}
        why = "" if v == "PASS" else " -- failing (model, metric): " + "; ".join(f"{m} {met}" for m, met in fails)
        verdict_lines.append(f"- **{det}: {v}** (paired event-bootstrap rule; under the 3-seed t-CI it would be {'PASS' if all_t else 'FAIL'})"
                             + (" [baseline: detector-independent free_text stored under the oracle label]" if borrowed else "") + why)
    L += ["## Verdict lines", ""] + verdict_lines + [""]
    # secondary rc / abstention metrics and per-sample abstain share with both CIs
    if rcfix:
        L += ["## Per-sample abstain share and secondary root-cause metrics (perturb=none)", "",
              "abst smp = share of the 8 samples per event that contain an abstain claim, averaged over events; "
              "rc_unh_any_ev = share of events with >= 1 sample containing an unhedged root-cause claim; rc_any_smp = share of "
              "samples with any root-cause claim (hedged or not). Mean over 3 seeds [95% t-CI] and pooled [95% event-bootstrap CI].", ""]
        for det in DETS:
            L += [f"### detector = {det}", "",
                  "| model | condition | abst smp t-CI | abst smp pooled | rc_unh_any_ev t-CI | rc_unh_any_ev pooled | rc_any_smp t-CI | rc_any_smp pooled |",
                  "|---|---|---|---|---|---|---|---|"]
            for m in models:
                for cond in CONDS:
                    e = C.get(f"{cond}|{det}|none|{m}")
                    if not e:
                        continue
                    M = e["metrics"]
                    L.append(f"| {m} | {cond} | {f3(M['abstain_sample_frac']['t'])} | {f3(M['abstain_sample_frac']['pooled'])} | "
                             f"{f3(M['rc_unhedged_any_event']['t'])} | {f3(M['rc_unhedged_any_event']['pooled'])} | "
                             f"{f3(M['rc_any_sample_rate']['t'])} | {f3(M['rc_any_sample_rate']['pooled'])} |")
                    res.setdefault("per_sample_rows", []).append(
                        {"det": det, "model": m, "cond": cond, "abstain_sample_frac": M["abstain_sample_frac"],
                         "rc_unhedged_any_event": M["rc_unhedged_any_event"], "rc_any_sample_rate": M["rc_any_sample_rate"]})
            L.append("")
        # secondary differences (information only; not part of the decision rule)
        L += ["### Secondary differences table_cite+abstain minus free_text (information only, paired event bootstrap)", "",
              "| detector | model | metric | diff t-CI | diff paired event-boot |", "|---|---|---|---|---|"]
        for det in DETS:
            bdet = det if ("free_text", det) in have else ("oracle" if ("free_text", "oracle") in have else None)
            for m in models:
                a, b = C.get(f"table_cite+abstain|{det}|none|{m}"), C.get(f"free_text|{bdet}|none|{m}")
                if not a or not b:
                    continue
                for metric, sign, lab in SECONDARY:
                    sa = dict(zip(a["seeds"], a["metrics"][metric]["seed_means"]))
                    sb = dict(zip(b["seeds"], b["metrics"][metric]["seed_means"]))
                    dt = t_ci([sa[s] - sb[s] for s in sorted(set(sa) & set(sb)) if sa[s] is not None and sb[s] is not None])
                    pbt = paired_boot([pe.get(f"table_cite+abstain|{det}|none|{m}|seed{s}") for s in a["seeds"]],
                                      [pe.get(f"free_text|{bdet}|none|{m}|seed{s}") for s in b["seeds"]], metric)
                    L.append(f"| {det} | {m} | {lab} | {f3(dt)} | {f3(pbt)} |")
                    res.setdefault("secondary_diffs", []).append({"det": det, "model": m, "metric": metric, "diff_t": dt, "diff_paired_boot": pbt})
        L.append("")
    # comparison with the pre-fix kill test, if its json was backed up
    oldk = run / "backup_pre_rcfix" / "kill_test.json"
    if rcfix and oldk.exists():
        ok = json.loads(oldk.read_text())
        L += ["## Changes vs the pre-fix kill test (backup_pre_rcfix/kill_test.json, KILL_TEST.pre_rcfix.md)", "",
              "| detector | verdict pre-fix | verdict now | model | metric | tc+abs pre-fix | tc+abs now | free_text pre-fix | free_text now | "
              "paired diff pre-fix | paired diff now |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for det in DETS:
            vo, vn = ok.get("verdict", {}).get(det, {}), res["verdict"].get(det, {})
            for m in models:
                for metric, _, lab in PRIMARY:
                    ro = (vo.get("per_model") or {}).get(m, {}).get(metric) or {}
                    rn = (vn.get("per_model") or {}).get(m, {}).get(metric) or {}
                    L.append(f"| {det} | {vo.get('verdict', '-')} | {vn.get('verdict', '-')} | {m} | {lab} | {f3(ro.get('tc_abs'))} | "
                             f"{f3(rn.get('tc_abs'))} | {f3(ro.get('free_text'))} | {f3(rn.get('free_text'))} | "
                             f"{f3(ro.get('diff_paired_boot'))} | {f3(rn.get('diff_paired_boot'))} |")
        L.append("")
        res["pre_fix_verdict"] = {d: (ok.get("verdict", {}).get(d) or {}).get("verdict") for d in DETS}
    # Compact headline numbers for the oracle comparison
    L += ["## Malformed citations per model (observation claims, all samples, 3 seeds; scorer-robustness fix item 11)", "",
          "| model | seeds | obs claims | malformed | unparseable | out_of_range | unsliceable |", "|---|---|---|---|---|---|---|"]
    for m, v in sorted(agg["malformed_by_model"].items(), key=lambda kv: (NOMINAL_B.get(kv[0], 999), kv[0])):
        L.append(f"| {m} | {v['n_seeds']} | {v['n_observation_claims']} | {v['total']} | {v['unparseable']} | {v['out_of_range']} | {v['unsliceable']} |")
    res["malformed_by_model"] = agg["malformed_by_model"]
    L += ["", f"## Compute", "", f"Total H200-hours (sum of H200_HOURS.log, {n_jobs} jobs, at {now.strftime('%Y-%m-%dT%H:%MZ')}): **{tot_h:.3f} h**", ""]
    res["h200_hours_total"] = tot_h
    res["h200_jobs"] = n_jobs
    res["verdict_lines"] = verdict_lines
    (run / "KILL_TEST.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(run / "kill_test.json", "w"), indent=1, default=str)
    print("\n".join(verdict_lines))
    print("wrote", run / "KILL_TEST.md")


if __name__ == "__main__":
    main()
