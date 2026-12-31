"""Interval widths of the evidence rows per detector (rebuilt test split) and why lstm_telemanom rows fail the interval check.
Reads rows_test.jsonl from row_scores.py (plain-script claims, one per evidence row). usage: python widths.py rows_test.jsonl OUT.json"""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
q = lambda x: {"n": len(x), "median": float(np.median(x)), "p25": float(np.percentile(x, 25)), "p75": float(np.percentile(x, 75)),
               "p90": float(np.percentile(x, 90)), "mean": float(np.mean(x))} if len(x) else None
out = {}
for det in ("oracle", "robust_z", "lstm_telemanom"):
    obs = [r for r in rows if r["det"] == det and r["type"] == "observation"]
    d = {"row_duration_s": q([r["duration_s"] for r in obs])}
    for ds in sorted({r["dataset"] for r in obs}):
        d[f"row_duration_s|{ds}"] = q([r["duration_s"] for r in obs if r["dataset"] == ds])
    g = [r for r in obs if r.get("gold_start")]
    import pandas as pd
    gw = [(pd.Timestamp(r["gold_end"]) - pd.Timestamp(r["gold_start"])).total_seconds() for r in g]
    d["matched_gold_width_s"] = q(gw)
    d["row_to_gold_width_ratio"] = q([r["duration_s"] / max(w, 1.0) for r, w in zip(g, gw)])
    d["tol_s_values"] = sorted({r["tol_s"] for r in obs})
    chok = [r for r in obs if r.get("sc_channel_ok") and not r.get("sc_malformed")]
    fail_iv = [r for r in chok if not r.get("sc_interval_ok")]
    d["n_rows"] = len(obs); d["n_on_gold_channel"] = len(chok); d["n_fail_interval_on_gold_channel"] = len(fail_iv)
    if fail_iv:
        ov = [r for r in fail_iv if (r.get("sc_iou") or 0) > 0]
        early = [r for r in fail_iv if r.get("start_off_s") is not None and r["start_off_s"] < -r["tol_s"]]
        late = [r for r in fail_iv if r.get("end_off_s") is not None and r["end_off_s"] > r["tol_s"]]
        d["fail_interval_overlapping_gold"] = len(ov) / len(fail_iv)
        d["fail_interval_starts_before_gold_minus_tol"] = len(early) / len(fail_iv)
        d["fail_interval_ends_after_gold_plus_tol"] = len(late) / len(fail_iv)
        d["fail_interval_row_duration_s"] = q([r["duration_s"] for r in fail_iv])
        d["fail_interval_start_offset_s"] = q([r["start_off_s"] for r in fail_iv if r.get("start_off_s") is not None])
        d["fail_interval_end_offset_s"] = q([r["end_off_s"] for r in fail_iv if r.get("end_off_s") is not None])
        ok = [r for r in chok if r.get("sc_interval_ok")]
        d["pass_interval_row_duration_s"] = q([r["duration_s"] for r in ok])
    out[det] = d
    print(det, json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 1) if isinstance(vv, float) else vv for kk, vv in v.items()}) for k, v in d.items()})[:1500])
json.dump(out, open(sys.argv[2], "w"), indent=1)
