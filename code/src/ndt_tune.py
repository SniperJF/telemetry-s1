"""Choose the Telemanom NDT smoothing_span / error_buffer on DEV windows only (PREREG_DEVIATIONS item 16).

Detector-only (no LLM). Windows = the 223 DEV windows of run 2 (reused by the scale run). Criterion (fixed before running):
maximise pooled micro interval F1 vs window gold (src/det_metrics.py); ties -> smaller smoothing_span, then smaller buffer.
Also reports lstm_static (old) and robust_z (thr 5) on the same windows. Never loads the locked test.

usage: python src/ndt_tune.py --windows-run runs/20261115_051645_run2_dev --out runs/<ts>_ndt_tune
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from detector import robust_z_detect  # noqa: E402
from learned_detector import LSTMBank, BANK_V2, lstm_detect, lstm_telemanom_detect, NDT_DEFAULTS  # noqa: E402
from det_metrics import window_counts, ivs_from_det, gold_of, aggregate  # noqa: E402

SPANS = [5, 10, 30, 60, 105]
BUFFERS = [2, 5, 10, 30, 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows-run", default=str(ROOT / "runs" / "20261115_051645_run2_dev"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wr = Path(args.windows_run)
    events = {e["event_id"]: e for e in json.loads((wr / "events_used.json").read_text())}
    assert all(e.get("split", "dev") != "test" for e in events.values()), "dev windows only"
    windows = pickle.loads((wr / "windows.pkl").read_bytes())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bank = LSTMBank(path=BANK_V2)
    cache = {}
    res = {"criterion": "max pooled micro interval F1 vs window gold; ties -> smaller span, smaller buffer", "grid": []}
    base = {"robust_z@5": [], "lstm_static": []}
    for eid, w in windows.items():
        g = gold_of(w)
        base["robust_z@5"].append(window_counts(g, ivs_from_det(robust_z_detect(w["df"], w["baseline_end"]))))
        base["lstm_static"].append(window_counts(g, ivs_from_det(lstm_detect(w["df"], w["baseline_end"], bank, events[eid].get("mission")))))
    res["reference"] = {k: aggregate(v) for k, v in base.items()}
    print("reference", json.dumps(res["reference"], indent=0), flush=True)
    for span, buf in itertools.product(SPANS, BUFFERS):
        cnt = []
        for eid, w in windows.items():
            d = lstm_telemanom_detect(w["df"], w["baseline_end"], bank, events[eid].get("mission"),
                                      params={"smoothing_span": span, "error_buffer": buf}, resid_cache=cache)
            cnt.append(window_counts(gold_of(w), ivs_from_det(d)))
        a = aggregate(cnt)
        res["grid"].append({"smoothing_span": span, "error_buffer": buf, **a})
        print(span, buf, {k: round(v, 4) if isinstance(v, float) else v for k, v in a.items()}, flush=True)
    best = sorted(res["grid"], key=lambda r: (-r["f1"], r["smoothing_span"], r["error_buffer"]))[0]
    res["chosen"] = {"smoothing_span": best["smoothing_span"], "error_buffer": best["error_buffer"], "f1": best["f1"]}
    res["ndt_defaults_in_code_at_run"] = NDT_DEFAULTS
    (out / "ndt_tune.json").write_text(json.dumps(res, indent=1))
    L = ["# Telemanom NDT tuning on DEV windows (detector only)", "", f"criterion: {res['criterion']}", "",
         "| setting | P | R | F1 | event recall | det/window |", "|---|---|---|---|---|---|"]
    for k, a in res["reference"].items():
        L.append(f"| {k} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} | {a['event_recall']:.3f} | {a['mean_det_per_window']:.2f} |")
    for r in res["grid"]:
        L.append(f"| ndt span={r['smoothing_span']} buf={r['error_buffer']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
                 f"{r['event_recall']:.3f} | {r['mean_det_per_window']:.2f} |")
    L += ["", f"**chosen:** {res['chosen']}"]
    (out / "NDT_TUNE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
