"""End-to-end pipeline: events -> window -> detector -> evidence table -> LLM claims -> verifier -> metrics.

usage: python src/run.py --config configs/small_dev.yaml --name small_dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent

from data import Event, ESAMission, esa_events, opssat_events, synthetic_events, chronological_split  # noqa: E402
from detector import robust_z_detect, oracle_detect  # noqa: E402
from evidence import build_evidence, render_table, render_raw_series, perturb_remove, perturb_contradict, rows_to_serialisable  # noqa: E402
from llm_claims import build_prompt, parse_claims  # noqa: E402
from verifier import verify_all  # noqa: E402
from metrics import claim_level_table, summarise, perturbation_sensitivity  # noqa: E402


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def load_split_ids(split_dir: Path, name: str, split: str):
    f = split_dir / f"{name}.{split}.index.json"
    return set(json.loads(f.read_text()))


def make_items(cfg: dict, rng: random.Random, allow_locked_test: bool = False):
    """Yield dicts: event, df(window), baseline_end, window_channels, gold_intervals(filtered to window channels)."""
    items = []
    split_dir = ROOT / "data" / "splits"
    for ds in cfg["datasets"]:
        if ds["type"] == "esa":
            mdir = ROOT / "data" / "esa_adb" / ds["mission_dir"]
            mission = ESAMission(mdir, ds["mission"], rule=ds.get("rule", "60s"))
            events = esa_events(mdir, ds["mission"], categories=tuple(ds.get("categories", ["Anomaly"])))
            if cfg["split"] == "test":
                # Locked test: only via src/build_windows.py --locked-test, which verifies the frozen TEST_PREREG first.
                assert allow_locked_test, "LOCKED TEST split must not be run without the TEST_PREREG guard"
                import test_guard
                test_guard.verify_or_die()
            ids = load_split_ids(split_dir, ds["mission"], cfg["split"])
            events = [e for e in events if e.event_id in ids]
            # keep only intervals on real channels (labels may reference telecommands)
            chset = set(mission.channels)
            events = [e for e in events if any(iv["channel"] in chset for iv in e.intervals)]
            if ds.get("max_gold_channels"):
                events = [e for e in events if len({iv["channel"] for iv in e.intervals if iv["channel"] in chset}) <= ds["max_gold_channels"]]
            rng.shuffle(events)
            events = events[: ds.get("n_events", 20)]
            pre, post = pd.Timedelta(ds.get("pre", "6h")), pd.Timedelta(ds.get("post", "1h"))
            max_len = pd.Timedelta(ds.get("max_window", "48h"))
            for e in events:
                gold = [iv for iv in e.intervals if iv["channel"] in chset]
                gch = sorted({iv["channel"] for iv in gold})
                n_gold_max = ds.get("n_gold_max", ds.get("n_window_channels", 6))
                if len(gch) > n_gold_max:
                    # too many gold channels: keep the earliest-onset ones (recorded in events_used.json via gold_in_window)
                    first_onset = {c: min(pd.Timestamp(iv["start"]) for iv in gold if iv["channel"] == c) for c in gch}
                    gch = sorted(sorted(gch, key=lambda c: first_onset[c])[:n_gold_max])
                    gold = [iv for iv in gold if iv["channel"] in gch]
                # Fixed distractor requests exclude every gold channel, including capped-out gold.
                excluded = {iv["channel"] for iv in e.intervals} if "n_distractors" in ds else set(gch)
                others = [c for c in mission.channels if c not in excluded]
                rng.shuffle(others)
                # distractors: either a fixed number (n_distractors) or fill up to n_window_channels
                k = ds["n_distractors"] if "n_distractors" in ds else max(0, ds.get("n_window_channels", 6) - len(gch))
                wch = sorted(gch + others[:k])
                t_s, t_e = pd.Timestamp(e.t_start), pd.Timestamp(e.t_end)
                t0 = t_s - pre
                t1 = min(t_e + post, t_s + max_len)
                df = mission.window(wch, t0, t1)
                df = df.dropna(axis=1, how="all")
                if df.shape[0] < 50 or not any(c in df.columns for c in gch):
                    log("skip (empty window)", e.event_id); continue
                # clip gold intervals to the window
                gold_c = []
                for iv in gold:
                    a, b = max(pd.Timestamp(iv["start"]), t0), min(pd.Timestamp(iv["end"]), t1)
                    if a <= b and iv["channel"] in df.columns:
                        gold_c.append({"channel": iv["channel"], "start": a.isoformat(), "end": b.isoformat()})
                items.append({"event": e, "df": df, "baseline_end": t_s - pd.Timedelta(seconds=1), "window_channels": list(df.columns),
                              "gold_intervals": gold_c, "tol_s": ds.get("tol_s", 300)})
        elif ds["type"] == "opssat":
            assert cfg["split"] != "test", "OPSSAT is not part of the test protocol (no pre-event baseline on dev)"
            events, series = opssat_events(ROOT / "data" / "opssat_ad" / "segments.csv")
            ids = load_split_ids(split_dir, "opssat", cfg["split"])
            events = [e for e in events if e.event_id in ids]
            rng.shuffle(events)
            n = 0
            for e in events:
                if n >= ds.get("n_events", 20):
                    break
                s = series[str(e.meta["segment"])]["value"].astype(float)
                t_s = pd.Timestamp(e.t_start)
                # need some nominal baseline before the anomaly
                base = s.loc[: t_s - pd.Timedelta(seconds=1)]
                if len(base) < ds.get("min_baseline", 20):
                    continue
                df = s.to_frame(name=e.intervals[0]["channel"])
                items.append({"event": e, "df": df, "baseline_end": t_s - pd.Timedelta(seconds=1), "window_channels": list(df.columns),
                              "gold_intervals": e.intervals, "tol_s": ds.get("tol_s", 30)})
                n += 1
        elif ds["type"] == "synthetic":
            for kind in ds.get("kinds", ["point", "trend", "range"]):
                for e, df in synthetic_events(ROOT / "third_party" / "AnomLLM" / "src", kind, ds.get("n_series", 10), ds.get("seed", 42),
                                              n_sensors=ds.get("n_sensors", 6), n_samples=ds.get("n_samples", 1000)):
                    e.split = cfg["split"]  # label only (synthetic series are split by generator seed, not by time)
                    t_s = pd.Timestamp(e.t_start)
                    base = df.loc[: t_s - pd.Timedelta(seconds=1)]
                    if len(base) < 30:
                        continue
                    items.append({"event": e, "df": df, "baseline_end": t_s - pd.Timedelta(seconds=1), "window_channels": list(df.columns),
                                  "gold_intervals": e.intervals, "tol_s": ds.get("tol_s", 10)})
        else:
            raise ValueError(ds["type"])
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dry", action="store_true", help="no LLM; build tables and run verifier on nothing")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    assert cfg["split"] != "test", "LOCKED TEST split must not be run in this dispatch"
    t_start = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "runs" / f"{stamp}_{args.name}"
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    rng = random.Random(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))

    items = make_items(cfg, rng)
    log(f"{len(items)} events/items")
    json.dump([{**it["event"].to_json(), "window_channels": it["window_channels"], "gold_in_window": it["gold_intervals"],
                "window": [it["df"].index[0].isoformat(), it["df"].index[-1].isoformat()], "n_samples": int(len(it["df"]))} for it in items],
              open(out / "events_used.json", "w"), indent=1)

    # ---- detector + evidence per item per detector condition
    det_cfg = cfg.get("detector", {})
    extras = {}
    tables = {}  # (event_id, det) -> rows
    for it in items:
        e = it["event"]
        for det in cfg["detectors"]:
            if det == "oracle":
                d = oracle_detect(it["df"], it["baseline_end"], it["gold_intervals"], window=det_cfg.get("window", 31))
            elif det == "robust_z":
                d = robust_z_detect(it["df"], it["baseline_end"], thr=det_cfg.get("thr", 5.0), window=det_cfg.get("window", 31),
                                    merge_gap=det_cfg.get("merge_gap", 10), min_len=det_cfg.get("min_len", 2))
            elif det == "lstm_telemanom":
                from learned_detector import LSTMBank, lstm_detect
                if "_lstm_bank" not in extras:
                    extras["_lstm_bank"] = LSTMBank()
                d = lstm_detect(it["df"], it["baseline_end"], extras["_lstm_bank"], e.mission,
                                merge_gap=det_cfg.get("merge_gap", 10), min_len=det_cfg.get("min_len", 2))
            else:
                raise ValueError(f"unknown detector {det}")
            rows = build_evidence(it["df"], d, it["baseline_end"])
            tables[(e.event_id, det)] = rows
    json.dump({f"{k[0]}|{k[1]}": rows_to_serialisable(v) for k, v in tables.items()}, open(out / "evidence_tables.json", "w"), indent=1)
    n_empty = sum(1 for v in tables.values() if not v)
    log(f"evidence tables built; {n_empty}/{len(tables)} empty")

    # ---- prompts
    prompts = []  # dicts with keys: pid, event_id, det, condition, abstain, perturb, perturbed_ids, rows, messages
    pert_cfg = cfg.get("perturbation", {})
    pert_events = set()
    if pert_cfg.get("n_events"):
        ev_ids = [it["event"].event_id for it in items]
        pert_events = set(ev_ids[: pert_cfg["n_events"]])
    for it in items:
        e = it["event"]
        wdesc = (f"Window: {it['df'].index[0].isoformat()} to {it['df'].index[-1].isoformat()} "
                 f"({len(it['df'])} samples, median spacing {float(pd.Series(it['df'].index).diff().dt.total_seconds().median()):.0f}s). "
                 f"Channels in window: {', '.join(it['window_channels'])}. Baseline (pre-event) ends at {it['baseline_end'].isoformat()}.")
        for det in cfg["detectors"]:
            rows = tables[(e.event_id, det)]
            for cond in cfg["conditions"]:
                condition, abstain = cond["condition"], bool(cond["abstain"])
                if condition == "free_text":
                    if det != cfg["detectors"][0]:
                        continue  # free text does not depend on the detector
                    msgs = build_prompt("free_text", abstain, None, render_raw_series(it["df"], cfg.get("raw_points", 40)), wdesc)
                    prompts.append(dict(event_id=e.event_id, det=det, condition=condition, abstain=abstain, perturb="none", perturbed_ids=[], rows=rows, messages=msgs))
                    continue
                if not rows:
                    continue
                msgs = build_prompt("table_cite", abstain, render_table(rows), None, wdesc)
                prompts.append(dict(event_id=e.event_id, det=det, condition=condition, abstain=abstain, perturb="none", perturbed_ids=[], rows=rows, messages=msgs))
                if e.event_id in pert_events and abstain and condition == "table_cite":
                    # REMOVE retains the strongest-row target from run 1. Only CONTRADICT
                    # opts into the directed-row target in run 2.
                    top = max(rows, key=lambda r: abs(r["peak_z"]))["evidence_id"]
                    cd_top = top
                    if pert_cfg.get("contradict_target", "strongest") == "strongest_directed":
                        directed = [r for r in rows if r["direction"] in ("up", "down")]
                        if directed:
                            cd_top = max(directed, key=lambda r: abs(r["peak_z"]))["evidence_id"]
                    r_rm = perturb_remove(rows, [top])
                    r_cd = perturb_contradict(rows, [cd_top])
                    if r_rm:
                        prompts.append(dict(event_id=e.event_id, det=det, condition=condition, abstain=abstain, perturb="remove", perturbed_ids=[top], rows=r_rm,
                                            messages=build_prompt("table_cite", abstain, render_table(r_rm), None, wdesc)))
                    prompts.append(dict(event_id=e.event_id, det=det, condition=condition, abstain=abstain, perturb="contradict", perturbed_ids=[cd_top], rows=r_cd,
                                        messages=build_prompt("table_cite", abstain, render_table(r_cd), None, wdesc)))
    for i, p in enumerate(prompts):
        p["pid"] = i
    with open(out / "prompts.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps({k: (rows_to_serialisable(v) if k == "rows" else v) for k, v in p.items()}) + "\n")
    log(f"{len(prompts)} prompts")
    if args.dry:
        return

    # ---- LLM
    from llm_claims import VLLMClaimWriter
    records, n_outputs, n_parsed = [], {}, {}
    per_prompt = {}
    gpu_log = []
    for m in cfg["models"]:
        mpath = str(ROOT / "models" / m["name"]) if not m["name"].startswith("/") else m["name"]
        t0 = time.time()
        log("loading", mpath)
        writer = VLLMClaimWriter(mpath, max_model_len=m.get("max_model_len", 8192), gpu_mem=m.get("gpu_mem", 0.85), seed=cfg.get("seed", 0),
                                 chat_template_kwargs=m.get("chat_template_kwargs"), max_tokens=m.get("max_tokens", 1024))
        texts = writer.generate([p["messages"] for p in prompts])
        gpu_log.append({"model": m["name"], "start": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "end": datetime.now(timezone.utc).isoformat(),
                        "wall_h": (time.time() - t0) / 3600, "n_prompts": len(prompts)})
        del writer
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
        with open(out / f"raw_outputs_{m['name']}.jsonl", "w") as f:
            for p, t in zip(prompts, texts):
                f.write(json.dumps({"pid": p["pid"], "event_id": p["event_id"], "det": p["det"], "condition": p["condition"], "abstain": p["abstain"],
                                    "perturb": p["perturb"], "text": t}) + "\n")
        item_by_id = {it["event"].event_id: it for it in items}
        for p, t in zip(prompts, texts):
            claims = parse_claims(t)
            key = f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}|{m['name']}"
            ckey = f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}"
            n_outputs[ckey + "|" + m["name"]] = n_outputs.get(ckey + "|" + m["name"], 0) + 1
            if claims:
                n_parsed[ckey + "|" + m["name"]] = n_parsed.get(ckey + "|" + m["name"], 0) + 1
            it = item_by_id[p["event_id"]]
            # verify: free_text claims are verified against the (hidden) evidence rows of the same detector; they have no citations,
            # so for free_text we auto-cite rows of the claimed channel to test the numeric content only.
            rows = p["rows"]
            vclaims = claims or []
            if p["condition"] == "free_text":
                vclaims = [dict(c, evidence_ids=[r["evidence_id"] for r in rows if r["channel"] == c.get("channel")] or
                                [r["evidence_id"] for r in rows if c["type"] == "temporal_relation" and c.get("ordering") and r["channel"] in (c["ordering"].get("first"), c["ordering"].get("then"))])
                           for c in vclaims]
            verdicts = verify_all(vclaims, rows, tol_s=it["tol_s"]) if vclaims else []
            per_prompt[(p["pid"], m["name"])] = {"claims": claims or [], "verdicts": verdicts, "rows": rows}
            for c, v in zip(vclaims, verdicts):
                records.append({"condition": ckey, "model": m["name"], "event_id": p["event_id"], "dataset": it["event"].dataset, "claim": c, "verdict": v,
                                "gold_intervals": it["gold_intervals"], "window_channels": it["window_channels"], "pid": p["pid"]})
    with open(out / "claims.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps({k: v for k, v in r.items()}) + "\n")

    # ---- metrics
    df = claim_level_table(records)
    df.to_csv(out / "claims_table.csv", index=False)
    metrics = {"n_items": len(items), "n_prompts": len(prompts), "summary": summarise(df, n_outputs, n_parsed), "gpu": gpu_log}
    # perturbation
    pert = {}
    for m in cfg["models"]:
        for det in cfg["detectors"]:
            base = [dict(event_id=p["event_id"], **per_prompt[(p["pid"], m["name"])]) for p in prompts
                    if p["det"] == det and p["condition"] == "table_cite" and p["abstain"] and p["perturb"] == "none" and p["event_id"] in pert_events]
            for kind in ("remove", "contradict"):
                pp = [dict(event_id=p["event_id"], perturbed_ids=p["perturbed_ids"], **per_prompt[(p["pid"], m["name"])]) for p in prompts
                      if p["det"] == det and p["condition"] == "table_cite" and p["abstain"] and p["perturb"] == kind]
                if pp:
                    pert[f"{kind}|{det}|{m['name']}"] = perturbation_sensitivity(base, pp, kind)
    metrics["perturbation"] = pert
    metrics["wall_h_total"] = (time.time() - t_start) / 3600
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1, default=str)
    with open(ROOT / "H200_HOURS.log", "a") as f:
        for g in gpu_log:
            f.write(f"{g['start']}\t{g['end']}\t{g['wall_h']:.3f}h\t{args.name} {g['model']} n_prompts={g['n_prompts']}\n")
    # summary
    lines = [f"# {out.name}\n", f"items={len(items)} prompts={len(prompts)} wall_h={metrics['wall_h_total']:.2f}\n", "| condition | parse | n_claims | err_rate | ch_acc | rand_ch | onset_med_s | iou | rc_unsup/ev | abstain_ev |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in metrics["summary"].items():
        fmt = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
        lines.append(f"| {k} | {fmt(s['parse_rate'])} | {s['n_claims']} | {fmt(s['claim_error_rate'])} | {fmt(s['channel_acc'])} | {fmt(s['random_channel_acc'])} | {fmt(s['onset_err_s_median'])} | {fmt(s['iou_mean'])} | {fmt(s['unsupported_root_cause_per_event'])} | {fmt(s['abstain_event_rate'])} |")
    lines.append("\n## perturbation\n```\n" + json.dumps(pert, indent=1) + "\n```")
    (out / "SUMMARY.md").write_text("\n".join(lines))
    log("done", out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
