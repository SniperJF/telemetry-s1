"""Telemetry S1 revision step 2: GPU ablations (A) citation isolation and (B) fair raw-telemetry baseline.

Post-hoc revision analysis (the plan was approved; the plan, Dec 15, 2026). Frozen code is imported unchanged: evidence tables come
from run_scale.build_tables, original prompts from llm_claims.build_prompt, scoring from run_scale.score_samples ->
clustered_score (the frozen official scorer). No frozen file is modified.

Conditions (condition names contain no '|'):
  table_cite     original evidence-table prompt with the cite instruction (regenerated anchor)
  table_nocite   (A) same evidence table, cite instruction replaced by the free_text sentence
                 "Describe the deviations you see. evidence_ids may be left empty."
  free_text      original raw-telemetry prompt, no detector output (regenerated anchor; detector-independent, stored
                 under the split's first detector label exactly as run_scale.py does)
  free_loc       (B) raw telemetry plus the detector's localization: one line per evidence row with channel, t_start,
                 t_end, duration_s (no evidence ids, direction, z-scores or onset lags), per detector
Each condition is run with and without the abstention instruction (+abstain). No REMOVE/CONTRADICT perturbations.

usage (work root):
  python ../code/run_ablation.py --split test --windows runs/20261215_posthoc_test_windows/w --out-dir runs/abl_test \
      --models Qwen2.5-7B-Instruct --seeds 0 [--build-only]
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import run_scale as rs  # noqa: E402
from evidence import render_table, render_raw_series, rows_to_serialisable  # noqa: E402
from llm_claims import build_prompt, VLLMClaimWriter  # noqa: E402

CITE_SENTENCE = ("Every claim MUST cite the evidence_id(s) it relies on and must be consistent with the cited rows "
                 "(channel, time window, direction, magnitude, ordering). Do not cite ids that are not in the table.\n")
NOCITE_SENTENCE = "Describe the deviations you see. evidence_ids may be left empty.\n"
LOC_HEADER = ("DETECTOR LOCALIZATION (the detector flagged these deviations; channel and time window only):\n"
              "| channel | t_start | t_end | duration_s |\n|---|---|---|---|\n")
RAW_HEADER = "RAW TELEMETRY (downsampled values per channel):\n"

SPLIT_DETECTORS = {
    "test": ["oracle", "robust_z", "lstm_telemanom"],
    "dev": ["oracle", "robust_z", "lstm_telemanom", "lstm_static"],
}
DET_CFG = {"thr": 5.0, "window": 31, "merge_gap": 10, "min_len": 2}


def render_localization(rows):
    lines = []
    for r in rows:
        lines.append(f"| {r['channel']} | {pd.Timestamp(r['t_start']).strftime('%Y-%m-%dT%H:%M:%S')} | "
                     f"{pd.Timestamp(r['t_end']).strftime('%Y-%m-%dT%H:%M:%S')} | {int(r['duration_s'])} |")
    return LOC_HEADER + "\n".join(lines)


def nocite_messages(abstain, table_md, wdesc):
    msgs = build_prompt("table_cite", abstain, table_md, None, wdesc)
    u = msgs[1]["content"]
    assert u.count(CITE_SENTENCE) == 1, "cite sentence not found exactly once"
    msgs = [dict(m) for m in msgs]
    msgs[1]["content"] = u.replace(CITE_SENTENCE, NOCITE_SENTENCE)
    return msgs


def freeloc_messages(abstain, rows, raw_text, wdesc):
    msgs = build_prompt("free_text", abstain, None, raw_text, wdesc)
    u = msgs[1]["content"]
    assert u.count(RAW_HEADER) == 1, "raw header not found exactly once"
    msgs = [dict(m) for m in msgs]
    msgs[1]["content"] = u.replace(RAW_HEADER, render_localization(rows) + "\n\n" + RAW_HEADER)
    return msgs


def build_prompts(events, windows, tables, detectors, raw_points=40):
    prompts = []
    for ev in events:
        eid = ev["event_id"]
        w = windows[eid]
        df = w["df"]
        wdesc = (f"Window: {df.index[0].isoformat()} to {df.index[-1].isoformat()} "
                 f"({len(df)} samples, median spacing {float(pd.Series(df.index).diff().dt.total_seconds().median()):.0f}s). "
                 f"Channels in window: {', '.join(list(df.columns))}. Baseline (pre-event) ends at {w['baseline_end'].isoformat()}.")
        raw_text = render_raw_series(df, raw_points)
        for abstain in (False, True):
            for det in detectors:
                rows = tables[(eid, det)]
                if not rows:
                    continue
                base = dict(event_id=eid, det=det, abstain=abstain, perturb="none", perturbed_ids=[], rows=rows,
                            tol_s=w["tol_s"])
                prompts.append(dict(base, condition="table_cite",
                                    messages=build_prompt("table_cite", abstain, render_table(rows), None, wdesc)))
                prompts.append(dict(base, condition="table_nocite",
                                    messages=nocite_messages(abstain, render_table(rows), wdesc)))
                prompts.append(dict(base, condition="free_loc",
                                    messages=freeloc_messages(abstain, rows, raw_text, wdesc)))
            rows0 = tables[(eid, detectors[0])]
            prompts.append(dict(event_id=eid, det=detectors[0], condition="free_text", abstain=abstain, perturb="none",
                                perturbed_ids=[], rows=rows0, tol_s=w["tol_s"],
                                messages=build_prompt("free_text", abstain, None, raw_text, wdesc)))
    for i, p in enumerate(prompts):
        p["pid"] = i
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "dev"], required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--score-only", action="store_true", help="only (re)score existing raw files; never generates")
    ap.add_argument("--arm", choices=["all", "anchors", "ablations"], default="all",
                    help="all: every condition (dev). anchors: table_cite + free_text only. ablations: table_nocite + free_loc only.")
    ap.add_argument("--smoke-events", type=int, default=0,
                    help="SMOKE ONLY: keep prompts of the first N events (separate --out-dir required)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events, windows = rs.load_reuse(Path(args.windows))
    splits = {e.get("split") for e in events}
    assert splits == {args.split}, f"split mismatch: {splits}"
    detectors = SPLIT_DETECTORS[args.split]
    tables = rs.build_tables(events, windows, detectors, DET_CFG, resid_cache={})
    prompts = build_prompts(events, windows, tables, detectors)
    if args.smoke_events:
        keep = {e["event_id"] for e in events[: args.smoke_events]}
        prompts = [p for p in prompts if p["event_id"] in keep]
        assert "smoke" in str(out), "smoke runs must write to an out-dir with 'smoke' in its name"
    if args.arm != "all":
        keep_c = {"anchors": {"table_cite", "free_text"}, "ablations": {"table_nocite", "free_loc"}}[args.arm]
        prompts = [p for p in prompts if p["condition"] in keep_c]
    idx = [{"pid": p["pid"], "event_id": p["event_id"], "det": p["det"], "condition": p["condition"],
            "abstain": p["abstain"], "perturb": p["perturb"]} for p in prompts]
    pj = out / ("prompts_index.json" if args.arm == "all" else f"prompts_index_{args.arm}.json")
    if args.arm != "all":
        full = out / "prompts_index.json"
        if full.exists():  # arm prompts must be the matching subset of the frozen full prompt index (same pids)
            fi = [d for d in json.loads(full.read_text()) if d["condition"] in keep_c]
            assert fi == idx, "arm prompts differ from the frozen full prompts_index.json"
    if pj.exists():
        assert json.loads(pj.read_text()) == idx, f"prompts differ from existing {pj.name} in out-dir"
    elif args.arm != "all":
        pj.write_text(json.dumps(idx))
    else:
        pj.write_text(json.dumps(idx))
        json.dump({f"{k[0]}|{k[1]}": rows_to_serialisable(v) for k, v in tables.items()},
                  open(out / "evidence_tables.json", "w"), indent=1)
        with open(out / "prompts_full.jsonl", "w") as f:
            for p in prompts:
                f.write(json.dumps({"pid": p["pid"], "event_id": p["event_id"], "det": p["det"],
                                    "condition": p["condition"], "abstain": p["abstain"], "messages": p["messages"]}) + "\n")
        (out / "config.yaml").write_text(yaml.safe_dump({"split": args.split, "windows": args.windows,
                                                         "detectors": detectors, "detector": DET_CFG,
                                                         "n_samples": 8, "temperature": 0.7, "raw_points": 40,
                                                         "conditions": ["table_cite", "table_nocite", "free_loc", "free_text"],
                                                         "perturbations": "none"}))
    cnt = defaultdict(int)
    for p in prompts:
        cnt[f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}"] += 1
    rs.log(len(events), "events;", len(prompts), "prompts;", dict(sorted(cnt.items())))
    if args.build_only:
        return
    n_samples, temperature = 8, 0.7
    for mname in args.models:
        mpath = ROOT / "models" / mname
        assert any(mpath.glob("*.safetensors")), f"missing model {mpath}"
        for seed in args.seeds:
            tag = "" if args.arm == "all" else f"_{args.arm}"
            raw_f = out / f"raw_{mname}_seed{seed}{tag}.jsonl"
            if raw_f.exists():
                rs.log("raw exists, scoring only", raw_f)
                by_pid = {}
                with raw_f.open() as f:
                    for line in f:
                        o = json.loads(line)
                        by_pid[o["pid"]] = o["samples"]
                texts_n = [by_pid[p["pid"]] for p in prompts]
            else:
                if args.score_only:
                    rs.log("score-only: missing", raw_f)
                    continue
                t0 = time.time()
                rs.log("loading", mpath, "seed", seed)
                writer = VLLMClaimWriter(str(mpath), max_model_len=8192, gpu_mem=0.90, seed=seed,
                                         max_tokens=1024, temperature=temperature, n=n_samples)
                texts_n = writer.generate([p["messages"] for p in prompts])
                wall_h = (time.time() - t0) / 3600
                del writer
                gc.collect()
                import torch
                torch.cuda.empty_cache()
                tmp = raw_f.with_suffix(".jsonl.partial")
                with tmp.open("w") as f:
                    for p, samples in zip(prompts, texts_n):
                        f.write(json.dumps({"pid": p["pid"], "event_id": p["event_id"], "det": p["det"],
                                            "condition": p["condition"], "abstain": p["abstain"],
                                            "perturb": p["perturb"], "seed": seed, "samples": samples}) + "\n")
                tmp.rename(raw_f)
                with open(out / "GEN_WALL.log", "a") as hf:
                    hf.write(f"{datetime.fromtimestamp(t0, timezone.utc).isoformat()}\t{datetime.now(timezone.utc).isoformat()}\t"
                             f"{wall_h:.3f}h\t{args.split} {mname} seed={seed} n_prompts={len(prompts)}\n")
                rs.log("generated", mname, "seed", seed, f"{wall_h:.3f}h")
            recs, clustered = rs.score_samples(prompts, texts_n, events, windows, mname, seed, n_samples)
            ev_by_g = defaultdict(set)
            for p in prompts:
                g = f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}|{mname}|seed{seed}"
                ev_by_g[g].add(p["event_id"])
            mrep = rs.malformed_report(recs, mname, seed)
            summ = rs.summarise_clustered(clustered, {k: sorted(v) for k, v in ev_by_g.items()}, mrep["per_group"],
                                          n_samples=n_samples)
            json.dump(summ, open(out / f"indep_sum_{mname}_seed{seed}{tag}.json", "w"), indent=1, default=str)
            json.dump(mrep, open(out / f"malformed_{mname}_seed{seed}{tag}.json", "w"), indent=1, default=str)
            # per-claim records (for later strict-scorer rescoring / audits)
            with open(out / f"claims_{mname}_seed{seed}{tag}.jsonl", "w") as f:
                for r in recs:
                    f.write(json.dumps(r, default=str) + "\n")
            rs.log("scored", mname, "seed", seed)


if __name__ == "__main__":
    main()
