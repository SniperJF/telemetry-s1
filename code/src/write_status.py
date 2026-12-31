"""Write STATUS.md at the project root from files on disk (chain log, H200_HOURS.log, seed_agg.json, lora summary).

usage: python src/write_status.py --scale runs/20261115_055836_scale --lora runs/<ts>_lora
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LA = ZoneInfo("America/Los_Angeles")


def h200_hours():
    tot, lines = 0.0, []
    f = ROOT / "H200_HOURS.log"
    if f.exists():
        for line in f.read_text().splitlines():
            m = re.search(r"\t([0-9.]+)h\t", line)
            if m:
                tot += float(m.group(1))
                lines.append(line)
    return tot, lines


def chain_steps(name="chain.log"):
    f = ROOT / "logs" / name
    steps = []
    if not f.exists():
        return steps
    for line in f.read_text().splitlines():
        if line.startswith("STEP_END"):
            m = re.match(r"STEP_END (\S+) rc=(\d+) wall_s=(\d+) (\S+)", line)
            if m:
                steps.append({"step": m.group(1), "rc": int(m.group(2)), "wall_h": int(m.group(3)) / 3600, "end_utc": m.group(4)})
        elif line.startswith("STEP_SKIPPED"):
            m = re.match(r"STEP_SKIPPED (\S+) reason=(\S+) (\S+)", line)
            if m:
                steps.append({"step": m.group(1), "rc": "skipped", "reason": m.group(2), "end_utc": m.group(3), "wall_h": 0.0})
        elif line.startswith("STEP_START"):
            m = re.match(r"STEP_START (\S+) (\S+)", line)
            if m:
                steps.append({"step": m.group(1), "rc": None, "start_utc": m.group(2)})
    # keep the last record per step
    last = {}
    for s in steps:
        if s["rc"] is None and s["step"] in last and last[s["step"]]["rc"] is not None:
            continue
        last[s["step"]] = s if (s["rc"] is not None or s["step"] not in last) else last[s["step"]]
    return list(last.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--lora", nargs="*", default=[], help="one or more runs/<ts>_lora* dirs")
    ap.add_argument("--chain", nargs="*", default=["chain.log:dv-telemetry-item2-3"],
                    help="chain logs in logs/ as name:tmux_session")
    args = ap.parse_args()
    args.chains = [c.split(":", 1) if ":" in c else (c, "?") for c in args.chain]
    scale = Path(args.scale)
    now = datetime.now(timezone.utc)
    L = [f"Updated {now.astimezone(LA).strftime('%Y-%m-%d %H:%M %Z')} ({now.strftime('%Y-%m-%dT%H:%MZ')}) by src/write_status.py.", ""]
    tot, lines = h200_hours()
    L += [f"## H200-hours (sum of H200_HOURS.log, {len(lines)} jobs): **{tot:.3f} h**", ""]
    for cname, tmx in args.chains:
        st = chain_steps(cname)
        if not st:
            continue
        done = (ROOT / "logs" / cname).read_text().find("CHAIN_DONE") >= 0
        L += [f"## Chain (tmux {tmx}, logs/{cname}){'' if done else ' -- NOT DONE (running or interrupted)'}", ""]
        for s in st:
            if s["rc"] is None:
                L.append(f"- {s['step']}: STARTED {s.get('start_utc')} (running or interrupted)")
            elif s["rc"] == "skipped":
                L.append(f"- {s['step']}: **SKIPPED** ({s['reason']}) at {s['end_utc']}")
            else:
                L.append(f"- {s['step']}: rc={s['rc']} wall={s['wall_h']:.2f}h end={s['end_utc']}" + (" **FAILED**" if s["rc"] else ""))
        L.append("")
        if cname == "chain.log":
            L += ["Note: rc=0 for the v1 LoRA steps only means the processes exited cleanly; LoRA v1 training diverged to NaN "
                  "(see the LoRA section below).", ""]
    agg = scale / "seed_agg.json"
    if agg.exists():
        a = json.loads(agg.read_text())
        L += [f"## Item 3 scale run ({scale.name}): across-seed aggregation (seed_agg.md)", "",
              f"seeds per model: {json.dumps(a['seeds_by_model'])}; missing: {json.dumps(a['missing_model_seeds'])}", ""]
        for t in a["text_summary"].values():
            L.append(f"- {t}")
        L += ["", "table_cite+abstain, perturb=none: claim precision mean over seeds [t-CI] / [pooled event CI]", "",
              "| detector | model | seeds | claim_prec t-CI | pooled | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain_ev | AURC | malformed |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        from aggregate_seeds import fmt, NOMINAL_B
        for det in ("oracle", "robust_z", "lstm_telemanom"):
            rows = [e for e in a["conditions"].values() if e["det"] == det and e["cond"] == "table_cite+abstain" and e["perturb"] == "none"]
            rows.sort(key=lambda e: (NOMINAL_B.get(e["model"], 999), e["model"]))
            for e in rows:
                M = e["metrics"]
                mc = e["malformed_citations"]
                L.append(f"| {det} | {e['model']} | {len(e['seeds'])} | {fmt(M['claim_precision']['t'])} | {fmt(M['claim_precision']['pooled'])} | "
                         f"{fmt(M['channel_acc']['t'])} | {fmt(M['iou']['t'])} | {fmt(M['direction_acc']['t'])} | "
                         f"{fmt(M['unsupported_root_cause_per_event']['t'])} | {fmt(M['abstain_event_rate']['t'])} | {fmt(e['aurc']['t'])} | "
                         f"{mc['sum_total']}/{mc['sum_observation_claims']} |")
        L += ["", "Malformed citations per model (scorer-robustness fix, PREREG_DEVIATIONS item 11):", ""]
        for m, v in a["malformed_by_model"].items():
            L.append(f"- {m}: {v['total']} of {v['n_observation_claims']} observation claims over {v['n_seeds']} seed(s) "
                     f"(unparseable {v['unparseable']}, out_of_range {v['out_of_range']}, unsliceable {v['unsliceable']}; scorer exceptions {v['scorer_exceptions']})")
        L.append("")
    else:
        L += [f"## Item 3 scale run: seed_agg.json not found in {scale}", ""]
    from eval_health import fmt_health, fmt_train
    from aggregate_seeds import fmt
    for lora in map(Path, args.lora):
        ls = lora / "lora_summary.json"
        if not ls.exists():
            L += [f"## LoRA SFT ({lora.name}): no lora_summary.json (not finished or failed; see logs/chain*.log)", ""]
            continue
        r = json.loads(ls.read_text())
        stats = {p.get("status") for p in r["pairs"].values()}
        verdict = ("FAILED" if stats <= {"failed_diverged", "failed_no_claims"} else
                   "OK" if stats == {"ok"} else "PARTIAL/MIXED: " + ", ".join(sorted(map(str, stats))))
        L += [f"## LoRA SFT ({lora.name}): {verdict} -- see {lora.name}/SUMMARY.md", ""]
        rs = lora / "diag_nan" / "replay_summary.json"
        pr = lora / "diag_nan" / "probe.json"
        if rs.exists():
            rsd = json.loads(rs.read_text())
            an = json.loads(pr.read_text()).get("anomaly", "") if pr.exists() else ""
            L += [f"- GPU replay of this training (Qwen2.5-3B, diag_nan/): first non-finite optimizer step = **{rsd.get('first_bad_step')}** "
                  f"(finite forward loss, non-finite backward); anomaly: {an[:120]} (PREREG_DEVIATIONS item 13)", ""]
        for pair, p in r["pairs"].items():
            st = p.get("status")
            if st != "ok":
                L.append(f"- {pair}: **{st}**")
                if p.get("eval_health"):
                    L.append(f"  - eval: {fmt_health(p['eval_health'])}")
                if "train_health" in p:
                    L.append(f"  - training: {fmt_train(p['train_health'])}")
                if not p.get("conditions"):
                    continue
            for det in ("oracle", "robust_z", "lstm_telemanom"):
                k = f"table_cite+abstain|{det}|none|{pair.split(':')[0]}"
                c = (p.get("conditions") or {}).get(k)
                if not c:
                    continue
                cp = c["claim_precision"]
                L.append(f"- {pair} | {det}: claim_prec LoRA {fmt(cp['lora'])} vs base {fmt(cp['base'])}; paired diff {fmt(cp['paired'])}; "
                         f"rc_unsup LoRA {fmt(c['unsupported_root_cause_per_event']['lora'])} vs {fmt(c['unsupported_root_cause_per_event']['base'])}; "
                         f"abstain LoRA {fmt(c['abstain_event_rate']['lora'])} vs {fmt(c['abstain_event_rate']['base'])}")
        L.append("")
    kt = scale / "kill_test.json"
    if kt.exists():
        k = json.loads(kt.read_text())
        L += [f"## Kill test (table_cite+abstain vs free_text; {scale.name}/KILL_TEST.md, generated {k['generated_utc'][:16]}Z)", ""]
        L += k.get("verdict_lines", []) + [""]
    L += ["## Caveats", "",
          "- PREREG_DEVIATIONS item 13: LoRA v1 failed (NaN); v2 retrains with the cuDNN-SDPA fix + finiteness guards, same data/hyperparameters.",
          "- PREREG_DEVIATIONS item 14: abstain_event_rate was 0 by construction in run_scale outputs before 2026-11-16; scale-run "
          "abstention was recounted from raw outputs (abstain_recount.json, same parser).",
          "- PREREG_DEVIATIONS item 15 (2026-11-16): run_scale clustered claims of ALL events of a group together (claim keys had no "
          "event id), so rc_unsup/event was ~1/223 by construction and precision/AURC/claims-per-event used per-group instead of "
          "per-event clusters. Fixed in src/clustered_score.py (clusters per prompt x key; rc_unsup/event now = unhedged root-cause "
          "claims per sample, averaged over samples and events); the scale run was rescored on CPU (backup_pre_rcfix/), LoRA v2 eval uses the fix.",
          "- DEV split only (223 events: Mission2 145, Mission1 33, synthetic 45); the locked test split was never loaded.",
          "- Scorer-robustness fix (PREREG_DEVIATIONS item 11) changed only IoU and direction_acc of earlier scale-run numbers (downward, <= 0.018).",
          "- LoRA targets are selected with the same independent scorer used for evaluation (PREREG_DEVIATIONS item 12).", ""]
    (ROOT / "STATUS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
