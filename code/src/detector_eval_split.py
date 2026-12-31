"""Detector-level interval precision / recall / F1 / event recall for a set of detector labels on a windows dir
(src/det_metrics.py definitions; gold = window gold). Used for DEV sensitivity (Task 3b) and, as pre-registered descriptive
output, on the locked-test windows (no tuning; frozen detectors).

usage: python src/detector_eval_split.py --windows runs/20261115_051645_run2_dev --dets oracle robust_z lstm_telemanom --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_scale import build_tables, parse_det  # noqa: E402,F401
from det_metrics import window_counts, gold_of, aggregate  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--dets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="detector_eval")
    args = ap.parse_args()
    wd = Path(args.windows)
    events = json.loads((wd / "events_used.json").read_text())
    if any(e.get("split") == "test" for e in events):
        import test_guard
        test_guard.assert_in_claimed_test_dir(wd)
    windows = pickle.loads((wd / "windows.pkl").read_bytes())
    tables = build_tables(events, windows, args.dets, {"thr": 5.0, "window": 31, "merge_gap": 10, "min_len": 2}, resid_cache={})
    res = {"windows": str(wd), "definitions": "src/det_metrics.py (window gold, >0 s overlap, micro P/R/F1)", "by_det": {}}
    for det in args.dets:
        counts = {"all": [], "esa_adb": [], "synthetic": []}
        for e in events:
            rows = tables[(e["event_id"], det)]
            ivs = [(r["channel"], pd.Timestamp(r["t_start"]), pd.Timestamp(r["t_end"])) for r in rows]
            c = window_counts(gold_of(windows[e["event_id"]]), ivs)
            counts["all"].append(c)
            counts.setdefault(e.get("dataset"), []).append(c)
        res["by_det"][det] = {k: aggregate(v) for k, v in counts.items() if v}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"# {args.tag}: detector interval metrics on {wd}", "", "| det | subset | P | R | F1 | event recall | rows/window | windows with rows |",
         "|---|---|---|---|---|---|---|---|"]
    for det, bd in res["by_det"].items():
        for sub, a in bd.items():
            L.append(f"| {det} | {sub} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} | {a['event_recall']:.3f} | "
                     f"{a['mean_det_per_window']:.2f} | {a['windows_with_rows']}/{a['n_windows']} |")
    (out / f"{args.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
