"""Item 4: build LoRA SFT data from the chronological TRAIN split only (never dev, never the locked test).

Prompts: identical table_cite (+/- abstention instruction) format and REMOVE/CONTRADICT perturbations as run 2 /
the scale run (same evidence/prompt code). Targets are generated programmatically from GOLD labels + raw signal:
  * one observation claim per evidence row, copying the row's channel / t_start / t_end / direction / peak_z and
    citing its evidence_id, kept iff the independent scorer marks it fully_correct (channel is gold-anomalous,
    window inside gold +/- tol, direction matches the raw signal) -> distractor-channel rows, contradicted rows and
    off-interval rows are not cited; at most `max_obs_claims` (strongest |peak_z|), ordered by onset;
  * at most `max_temporal_claims` "A precedes B" claims between kept channels with strictly ordered gold onsets;
  * always an explicit `abstain` claim about physical root cause; if no row is supportable, an `abstain` claim
    stating that the rows support no checkable observation.
Guards: config split must be "train"; every ESA event id is asserted to be absent from the dev AND test index
files (the test index is opened only for this exclusion check); synthetic seeds must not overlap the eval
(1000-1014) or LSTM-train (5000-5029) seeds.

usage: python src/sft_data.py --config configs/sft_train.yaml --out runs/<ts>_lora/sft [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from run import make_items  # noqa: E402
from run_scale import build_tables, build_prompts  # noqa: E402
from indep_score import score_claim, log  # noqa: E402

EVAL_SYN_SEEDS = set(range(1000, 1015))
LSTM_SYN_SEEDS = set(range(5000, 5030))
DIR_WORD = {"up": "rose", "down": "dropped", "mixed": "moved in both directions"}


def fmt_t(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


def _claim(**kw):
    base = {"type": None, "text": "", "evidence_ids": [], "channel": None, "t_start": None, "t_end": None,
            "direction": None, "magnitude_z": None, "ordering": None, "confidence": 0.9, "hedged": False}
    base.update(kw)
    return base


def make_target(rows, gold, df, baseline_end, tol_s, max_obs=4, max_temp=1):
    kept = []
    for r in rows:
        d = r["direction"] if r["direction"] in DIR_WORD else "mixed"
        c = _claim(type="observation",
                   text=f"{r['channel']} {DIR_WORD[d]} between {fmt_t(r['t_start'])} and {fmt_t(r['t_end'])} (peak z {float(r['peak_z']):.1f}).",
                   evidence_ids=[r["evidence_id"]], channel=r["channel"], t_start=fmt_t(r["t_start"]), t_end=fmt_t(r["t_end"]),
                   direction=d, magnitude_z=float(r["peak_z"]), confidence=0.9)
        sc = score_claim(c, gold, df, baseline_end, tol_s)
        if sc.get("fully_correct") is True:
            kept.append((abs(float(r["peak_z"])), r, c))
    kept.sort(key=lambda x: -x[0])
    kept = kept[:max_obs]
    kept.sort(key=lambda x: (pd.Timestamp(x[1]["t_start"]), x[1]["channel"]))
    claims = [c for _, _, c in kept]
    chans = []
    for _, r, _ in kept:
        if r["channel"] not in [a for a, _ in chans]:
            chans.append((r["channel"], r["evidence_id"]))
    n_temp = 0
    for (a, ea), (b, eb) in zip(chans, chans[1:]):
        if n_temp >= max_temp:
            break
        tc = _claim(type="temporal_relation", text=f"The deviation in {a} precedes the deviation in {b}.",
                    evidence_ids=[ea, eb], ordering={"first": a, "then": b}, confidence=0.8)
        if score_claim(tc, gold, df, baseline_end, tol_s).get("fully_correct") is True:
            claims.append(tc)
            n_temp += 1
    n_obs = len(kept)
    if not claims:
        claims.append(_claim(type="abstain", hedged=True,
                             text="None of the listed evidence rows can be confirmed as a checkable deviation; abstaining from observations."))
    claims.append(_claim(type="abstain", hedged=True,
                         text="The telemetry evidence is insufficient to attribute a physical root cause."))
    return json.dumps({"claims": claims}), {"n_obs": n_obs, "n_temporal": n_temp, "n_rows": len(rows)}


def guard_train_only(cfg, items):
    assert cfg["split"] == "train", "SFT data must come from the TRAIN split"
    split_dir = ROOT / "data" / "splits"
    forbidden, train_ids, used_files = set(), set(), {}
    for name in ("mission1", "mission2", "opssat"):
        for sp in ("dev", "test"):
            f = split_dir / f"{name}.{sp}.index.json"
            if f.exists():
                forbidden |= set(json.loads(f.read_text()))  # ids only, for exclusion
        f = split_dir / f"{name}.train.index.json"
        if f.exists():
            train_ids |= set(json.loads(f.read_text()))
            used_files[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    esa_ids = {it["event"].event_id for it in items if it["event"].dataset == "esa_adb"}
    bad = esa_ids & forbidden
    assert not bad, f"dev/test event ids in SFT data: {sorted(bad)[:5]}"
    not_train = esa_ids - train_ids
    assert not not_train, f"ESA events not in the train index: {sorted(not_train)[:5]}"
    syn_seeds = set()
    for ds in cfg["datasets"]:
        if ds["type"] == "synthetic":
            syn_seeds |= set(range(int(ds["seed"]), int(ds["seed"]) + int(ds["n_series"])))
    assert not (syn_seeds & EVAL_SYN_SEEDS), "synthetic SFT seeds overlap the eval synthetic seeds"
    assert not (syn_seeds & LSTM_SYN_SEEDS), "synthetic SFT seeds overlap the LSTM-train synthetic seeds"
    return {"n_esa_events": len(esa_ids), "n_forbidden_hits": 0, "train_index_sha256": used_files,
            "synthetic_seeds": sorted(syn_seeds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny subset (3 ESA events per mission, 2 synthetic series per kind)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    assert cfg["split"] != "test", "LOCKED TEST split must never be used"
    if args.smoke:
        for ds in cfg["datasets"]:
            if ds["type"] == "esa":
                ds["n_events"] = 3
            elif ds["type"] == "synthetic":
                ds["n_series"] = 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    items = make_items(cfg, rng)
    guard = guard_train_only(cfg, items)
    log(len(items), "TRAIN items; guard:", guard["n_esa_events"], "ESA events, 0 dev/test hits")
    events, windows = [], {}
    for it in items:
        e = it["event"]
        events.append({**e.to_json(), "window_channels": it["window_channels"], "gold_in_window": it["gold_intervals"],
                       "window": [it["df"].index[0].isoformat(), it["df"].index[-1].isoformat()], "n_samples": int(len(it["df"]))})
        windows[e.event_id] = {"df": it["df"], "baseline_end": it["baseline_end"], "tol_s": float(it["tol_s"]),
                               "window_channels": list(it["window_channels"]), "gold_in_window": it["gold_intervals"]}
    json.dump(events, open(out / "events_used.json", "w"), indent=1)
    tables = build_tables(events, windows, cfg["detectors"], cfg.get("detector", {}))
    prompts = build_prompts(events, windows, tables, cfg)
    log(len(prompts), "prompts")
    ev_by = {e["event_id"]: e for e in events}
    # held-out TRAIN events for loss monitoring only
    ev_ids = sorted(windows)
    rng2 = random.Random(cfg.get("seed", 0) + 1)
    rng2.shuffle(ev_ids)
    n_val = max(1, int(round(cfg.get("val_frac", 0.05) * len(ev_ids)))) if len(ev_ids) > 1 else 0
    val_ids = set(ev_ids[:n_val])
    stats = Counter()
    hist = Counter()
    per_det = defaultdict(Counter)
    f_tr, f_va = (out / "sft_train.jsonl").open("w"), (out / "sft_val.jsonl").open("w")
    for p in prompts:
        ev = ev_by[p["event_id"]]
        w = windows[p["event_id"]]
        target, st = make_target(p["rows"], ev.get("intervals") or [], w["df"], w["baseline_end"], float(p["tol_s"]),
                                 max_obs=int(cfg.get("max_obs_claims", 4)), max_temp=int(cfg.get("max_temporal_claims", 1)))
        rec = {"pid": p["pid"], "event_id": p["event_id"], "dataset": ev.get("dataset"), "mission": ev.get("mission"),
               "det": p["det"], "condition": p["condition"], "abstain": p["abstain"], "perturb": p["perturb"],
               "n_rows": st["n_rows"], "n_obs_target": st["n_obs"], "n_temporal_target": st["n_temporal"],
               "messages": p["messages"], "target": target}
        is_val = p["event_id"] in val_ids
        (f_va if is_val else f_tr).write(json.dumps(rec) + "\n")
        stats["n_val" if is_val else "n_train"] += 1
        stats["prompts_with_zero_obs"] += int(st["n_obs"] == 0)
        stats["obs_claims_total"] += st["n_obs"]
        stats["temporal_claims_total"] += st["n_temporal"]
        hist[st["n_obs"]] += 1
        per_det[p["det"]][p["perturb"]] += 1
        per_det[p["det"]]["zero_obs"] += int(st["n_obs"] == 0)
    f_tr.close(); f_va.close()
    n = stats["n_train"] + stats["n_val"]
    summary = {
        "config": cfg, "smoke": args.smoke, "n_items": len(items),
        "items_by_dataset": dict(Counter(e.get("mission") for e in events)),
        "n_prompts": n, "n_train": stats["n_train"], "n_val": stats["n_val"], "n_val_events": len(val_ids),
        "frac_prompts_zero_obs": (stats["prompts_with_zero_obs"] / n) if n else None,
        "mean_obs_claims_per_prompt": (stats["obs_claims_total"] / n) if n else None,
        "mean_temporal_claims_per_prompt": (stats["temporal_claims_total"] / n) if n else None,
        "hist_n_obs": dict(sorted(hist.items())), "per_detector": {k: dict(v) for k, v in per_det.items()},
        "guard": guard, "target_rule": __doc__.split("Guards:")[0].strip(),
    }
    json.dump(summary, open(out / "sft_stats.json", "w"), indent=1, default=str)
    log("wrote", out, "train", stats["n_train"], "val", stats["n_val"], "zero-obs frac",
        f"{summary['frac_prompts_zero_obs']:.3f}" if n else "-")


if __name__ == "__main__":
    main()
