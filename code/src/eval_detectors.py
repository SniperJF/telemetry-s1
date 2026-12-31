"""Detector-level event/interval precision and recall on DEV windows.

Uses the same windows as a run (reconstructed via make_items). LSTM bank must already be trained.
Never touches the locked test split.

usage: python src/eval_detectors.py --run runs/20261115_051645_run2_dev
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from detector import robust_z_detect, oracle_detect  # noqa: E402
from learned_detector import LSTMBank, lstm_detect  # noqa: E402
from indep_score import log, bootstrap_ci  # noqa: E402


def overlap(a0, a1, b0, b1) -> bool:
    return (min(a1, b1) - max(a0, b0)).total_seconds() > 0


def pr_for(gold, det_ivs):
    """gold/det_ivs: list of (channel, t0, t1). Interval-level P/R; event hit if any gold overlapped."""
    tp_g = 0
    for ch, a, b in gold:
        if any(c == ch and overlap(a, b, x, y) for c, x, y in det_ivs):
            tp_g += 1
    rec = tp_g / len(gold) if gold else np.nan
    tp_d = 0
    for ch, a, b in det_ivs:
        if any(c == ch and overlap(a, b, x, y) for c, x, y in gold):
            tp_d += 1
    prec = tp_d / len(det_ivs) if det_ivs else np.nan
    event_hit = any(
        any(c == ch and overlap(a, b, x, y) for c, x, y in det_ivs)
        for ch, a, b in gold
    ) if gold else False
    return rec, prec, event_hit, len(gold), len(det_ivs)


def ivs_from_det(d: dict):
    out = []
    for ch, info in d.items():
        for a, b in info.get("intervals") or []:
            out.append((ch, pd.Timestamp(a), pd.Timestamp(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run)
    cache = run_dir / "windows.pkl"
    events = {e["event_id"]: e for e in json.loads((run_dir / "events_used.json").read_text())}
    if cache.exists():
        windows = pickle.loads(cache.read_bytes())
    else:
        raise SystemExit("windows.pkl missing; run indep_score.py first")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    det_cfg = cfg.get("detector", {})
    bank = LSTMBank(device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    has_lstm = bool(bank.models)

    per = {k: [] for k in (["oracle", "robust_z"] + (["lstm_telemanom"] if has_lstm else []))}
    skipped = {"lstm_no_model": 0}
    for eid, w in windows.items():
        ev = events[eid]
        df, base = w["df"], w["baseline_end"]
        gold = [(iv["channel"], pd.Timestamp(iv["start"]), pd.Timestamp(iv["end"])) for iv in ev["intervals"]
                if iv["channel"] in df.columns]
        # also gold_in_window
        gold_w = [(iv["channel"], pd.Timestamp(iv["start"]), pd.Timestamp(iv["end"])) for iv in (w.get("gold_in_window") or [])]
        dets = {
            "oracle": oracle_detect(df, base, w["gold_in_window"], window=det_cfg.get("window", 31)),
            "robust_z": robust_z_detect(df, base, thr=det_cfg.get("thr", 5.0), window=det_cfg.get("window", 31),
                                        merge_gap=det_cfg.get("merge_gap", 10), min_len=det_cfg.get("min_len", 2)),
        }
        if has_lstm:
            miss = ev.get("mission")
            d = lstm_detect(df, base, bank, miss)
            dets["lstm_telemanom"] = d
            if not d:
                skipped["lstm_no_model"] += 1
        for name, d in dets.items():
            rec, prec, hit, ng, nd = pr_for(gold_w, ivs_from_det(d))
            rec_full, prec_full, hit_full, ngf, ndf = pr_for(gold, ivs_from_det(d))
            per[name].append({
                "event_id": eid, "dataset": ev.get("dataset"), "mission": ev.get("mission"),
                "interval_recall_window_gold": rec, "interval_precision_window_gold": prec,
                "event_recall_window_gold": float(hit),
                "interval_recall_full_gold": rec_full, "interval_precision_full_gold": prec_full,
                "event_recall_full_gold": float(hit_full),
                "n_gold_window": ng, "n_det": nd, "n_gold_full": ngf,
            })

    summary = {}
    for name, rows in per.items():
        def col(k):
            return [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]
        summary[name] = {
            "n_events": len(rows),
            "interval_recall_window_gold": bootstrap_ci(col("interval_recall_window_gold")),
            "interval_precision_window_gold": bootstrap_ci(col("interval_precision_window_gold")),
            "event_recall_window_gold": bootstrap_ci(col("event_recall_window_gold")),
            "interval_recall_full_gold": bootstrap_ci(col("interval_recall_full_gold")),
            "interval_precision_full_gold": bootstrap_ci(col("interval_precision_full_gold")),
            "event_recall_full_gold": bootstrap_ci(col("event_recall_full_gold")),
            "mean_n_det": float(np.mean([r["n_det"] for r in rows])) if rows else None,
        }
        # ESA-only
        esa = [r for r in rows if r["dataset"] == "esa_adb"]
        syn = [r for r in rows if r["dataset"] == "synthetic"]
        for tag, subset in (("esa", esa), ("synthetic", syn)):
            def col2(k):
                return [r[k] for r in subset if r[k] is not None and np.isfinite(r[k])]
            summary[name][tag] = {
                "n_events": len(subset),
                "interval_recall_window_gold": bootstrap_ci(col2("interval_recall_window_gold")),
                "interval_precision_window_gold": bootstrap_ci(col2("interval_precision_window_gold")),
                "event_recall_window_gold": bootstrap_ci(col2("event_recall_window_gold")),
            }
    out = {"summary": summary, "skipped": skipped, "n_windows": len(windows), "has_lstm": has_lstm}
    json.dump(out, open(run_dir / "detector_eval.json", "w"), indent=1, default=str)
    lines = ["# Detector eval on run windows (dev only)", "",
             "| detector | n | int-recall (window gold) | int-prec (window gold) | event-recall |",
             "|---|---|---|---|---|"]
    from indep_score import fmt_ci
    for name, s in summary.items():
        lines.append(
            f"| {name} | {s['n_events']} | {fmt_ci(s['interval_recall_window_gold'])} | "
            f"{fmt_ci(s['interval_precision_window_gold'])} | {fmt_ci(s['event_recall_window_gold'])} |"
        )
    (run_dir / "detector_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log("wrote", run_dir / "detector_eval.json")


if __name__ == "__main__":
    main()
