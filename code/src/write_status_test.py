"""Write STATUS.md for the locked-test + extras chain (logs/chain_test.log) with per-step ETA (America/Los_Angeles).

ETA model: per-step estimates in hours derived from DEV wall times in H200_HOURS.log (dev scale run per model x seed, LoRA v2
eval, 2918 / 2472 prompts per model x seed), scaled by the number of prompts expected for the step (test: n_test_windows /
223 dev windows; sensitivity: 11 detector settings x 1 condition vs 14 prompts/event; NDT dev re-run: 4 of 14 prompts/event),
plus ~1 min per model x seed for loading/scoring. Remaining steps are chained from the end of the last finished step (or now).

usage: python src/write_status_test.py --stamp <chain stamp>
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LA = ZoneInfo("America/Los_Angeles")
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
from write_status import h200_hours, chain_steps  # noqa: E402

# dev wall h per model x seed (H200_HOURS.log, scale run 2918 prompts; LoRA v2 2472 prompts)
DEV_H = {"Qwen2.5-3B-Instruct": 0.145, "Qwen2.5-7B-Instruct": 0.242, "Qwen3-8B": 0.401, "Qwen2.5-14B-Instruct": 0.686,
         "Qwen3-14B": 0.773, "Qwen2.5-32B-Instruct": 1.381, "Qwen2.5-7B-Instruct-lora-sft-v2": 0.158 * 2918 / 2472,
         "Qwen2.5-3B-Instruct-lora-sft-v2": 0.099 * 2918 / 2472}
OVH = 1 / 60.0


def plan(scale_test: float):
    P = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]
    L = ["Qwen2.5-3B-Instruct-lora-sft-v2", "Qwen2.5-7B-Instruct-lora-sft-v2"]
    S = ["Qwen3-8B", "Qwen2.5-14B-Instruct", "Qwen3-14B", "Qwen2.5-32B-Instruct"]
    gen = lambda ms, f: sum(3 * (DEV_H[m] * f + OVH) for m in ms)  # noqa: E731
    lora_frac = 12 / 14  # LoRA prompts: no free_text
    return [("t00_guard", 0.005), ("t01_windows", 0.1), ("t02_detector_eval_test", 0.05),
            ("t10_primary_prompted", gen(P, scale_test)), ("t11_primary_lora", gen(L, scale_test * lora_frac)),
            ("t12_secondary_prompted", gen(S, scale_test)), ("t20_agg_prompted", 0.01), ("t21_agg_lora", 0.01),
            ("t22_test_verdict", 0.02), ("t23_test_ablations", 0.02), ("e01_dev_ablations", 0.02),
            ("e02_dev_sensitivity", gen(["Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct-lora-sft-v2"], 11 / 14)),
            ("e03_dev_sens_agg", 0.01), ("e04_dev_sens_det", 0.05), ("e05_dev_det_main", 0.03),
            ("e06_judge_sample_dev", 0.4), ("e07_judge_sample_test", 0.5), ("e08_judge_dev", 0.15), ("e09_judge_stats_dev", 0.01),
            ("e08_judge_test", 0.15), ("e09_judge_stats_test", 0.01),
            ("e10_dev_ndt_primary", gen(P + L, 4 / 14)), ("e11_dev_ndt_agg", 0.01), ("e12_dev_verdict", 0.02),
            ("e13_paper_pkg", 0.05), ("e14_status", 0.0), ("e15_dev_ndt_secondary", gen(S, 4 / 14)),
            ("e16_dev_ndt_agg2", 0.01), ("e17_dev_verdict2", 0.02), ("e18_paper_pkg2", 0.05), ("e19_status", 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", required=True)
    args = ap.parse_args()
    td = ROOT / "runs" / f"{args.stamp}_test"
    ws = td / "windows" / "windows_summary.json"
    n_test = json.loads(ws.read_text())["n_items"] if ws.exists() else None
    scale = (n_test / 223.0) if n_test else 296 / 223.0
    steps = {s["step"]: s for s in chain_steps("chain_test.log")}
    now = datetime.now(timezone.utc)
    rows = []
    anchor = None
    for name, est in plan(scale):
        s = steps.get(name)
        if s and s.get("rc") is not None:
            end = datetime.fromisoformat(s["end_utc"].replace("Z", "+00:00"))
            anchor = end
            rows.append((name, f"{est:.2f}", f"rc={s['rc']} wall={s.get('wall_h', 0):.2f}h", end.astimezone(LA).strftime("%m-%d %H:%M")))
        elif s and s.get("rc") is None:
            st = datetime.fromisoformat(s["start_utc"].replace("Z", "+00:00"))
            eta = st + timedelta(hours=est)
            anchor = max(eta, now)
            rows.append((name, f"{est:.2f}", f"RUNNING since {st.astimezone(LA).strftime('%m-%d %H:%M')}", "~" + eta.astimezone(LA).strftime("%m-%d %H:%M")))
        else:
            base = max(anchor or now, now)
            eta = base + timedelta(hours=est)
            anchor = eta
            rows.append((name, f"{est:.2f}", "pending", "~" + eta.astimezone(LA).strftime("%m-%d %H:%M")))
    tot, lines = h200_hours()
    L = [f"Updated {now.astimezone(LA).strftime('%Y-%m-%d %H:%M %Z')} by src/write_status_test.py.", "",
         f"## H200-hours (sum of H200_HOURS.log, {len(lines)} jobs): **{tot:.3f} h**", "",
         f"## Locked-test + extras chain (tmux dv-telemetry-test, logs/chain_test.log), stamp {args.stamp}", "",
         f"Test dir: runs/{args.stamp}_test (test windows: {n_test if n_test is not None else 'not built yet'}; ETA scale vs dev "
         f"{scale:.2f}x). Pre-registration: TEST_PREREG.md (sha256 in TEST_PREREG.sha256), PREREG_DEVIATIONS items 16-17.", "",
         "| step | est h | state | end / ETA (America/Los_Angeles) |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    logf = ROOT / "logs" / "chain_test.log"
    if logf.exists():
        flags = [l for l in logf.read_text().splitlines() if l.startswith(("STEP_FAILED", "TEST_STOPPED", "GPU_BUSY", "TEST_PART_DONE", "CHAIN_END"))]
        if flags:
            L += ["", "Chain flags:", ""] + [f"- {l}" for l in flags[-20:]]
    tv = td / "TEST_VERDICT.md"
    if tv.exists():
        V = json.loads((td / "test_verdict.json").read_text())
        L += ["", "## TEST verdict (frozen revised rule)", "", f"- PRIMARY line: **{V['line_verdict']['primary']['verdict']}**; "
              f"secondary (reported): {V['line_verdict']['secondary_reported']['verdict']}; original dev rule: " +
              ", ".join(f"{d}: {v['verdict']}" for d, v in V["original_rule"].items()), f"- details: runs/{args.stamp}_test/TEST_VERDICT.md"]
    pk = ROOT / "paper_pkg" / "RESULTS.md"
    if pk.exists():
        L += ["", f"paper_pkg/ built (RESULTS.md mtime {datetime.fromtimestamp(pk.stat().st_mtime, timezone.utc).astimezone(LA).strftime('%m-%d %H:%M %Z')})."]
    (ROOT / "STATUS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
