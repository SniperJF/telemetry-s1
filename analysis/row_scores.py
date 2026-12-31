"""the authors, 2026-12-30. Per-row scoring of the plain copy script's claims (frozen scorer + strict checks a/b/c).
Reuses the frozen scorer (code/src at 5a4b456) and kill_test/strict_scorer.Strict (6db6842 fixed version) unchanged.
Output: one JSONL row per (split, event, detector, claim) with features and every scorer sub-check.
usage: python row_scores.py --src SRC --kt KILL_TEST_DIR --split NAME --events E --windows W --tables T --out OUT.jsonl
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
for k in ("src", "kt", "split", "events", "windows", "tables", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--detectors", default="oracle,robust_z,lstm_telemanom")
a = ap.parse_args()
sys.path.insert(0, a.src); sys.path.insert(0, a.kt)
import indep_score as isp
import clustered_score as cs
from strict_scorer import Strict
import det_baseline as DB

S = Strict(isp, isp.norm_channel)
events = json.loads(Path(a.events).read_text())
windows = pickle.loads(Path(a.windows).read_bytes())
tables = json.loads(Path(a.tables).read_text())
out = open(a.out, "w")
n = 0
for det in a.detectors.split(","):
    for ev in events:
        eid = ev["event_id"]
        rows = tables.get(f"{eid}|{det}") or []
        if not rows:
            continue
        w = windows[eid]
        gold = ev.get("intervals") or []
        tol = float(w["tol_s"])
        text, abst = DB.make_completion(rows)
        claims = json.loads(text)["claims"]
        known = list(w["df"].columns)
        absz = sorted([abs(float(r["peak_z"])) for r in rows], reverse=True)
        byid = {r["evidence_id"]: r for r in rows}
        chan_counts = {}
        for r in rows:
            chan_counts[r["channel"]] = chan_counts.get(r["channel"], 0) + 1
        gch = isp.gold_by_channel(gold)
        for ci, c in enumerate(claims):
            sc = isp.score_claim(c, gold, w["df"], w["baseline_end"], tol)
            rec = {"split": a.split, "event_id": eid, "dataset": ev.get("dataset"), "det": det, "ci": ci,
                   "type": sc.get("type"), "eligible": bool(sc.get("eligible")), "weak_abstain_event": bool(abst),
                   "key": repr(cs.safe_claim_key(c, tol)), "n_rows": len(rows), "tol_s": tol,
                   "frozen_ok": sc.get("fully_correct") is True}
            for k in ("channel_ok", "interval_ok", "dir_ok", "mag_ok", "iou", "onset_err_s", "raw_direction",
                      "mean_shift_z", "peak_z", "time_status", "malformed", "order_ok"):
                if k in sc:
                    rec["sc_" + k] = sc[k]
            if rec["eligible"]:
                fa, fb, fc = S.check_a(c, rows), S.check_b(c, rows), S.check_c(c, known)
                rec.update({"a": bool(fa), "b": bool(fb), "c": bool(fc),
                            "strict_ok": bool(rec["frozen_ok"] and fa and fb and fc)})
            if rec["type"] == "observation":
                r = byid[c["evidence_ids"][0]]
                ch = isp.norm_channel(r["channel"])
                giv = gch.get(ch) or []
                rec.update({"evidence_id": r["evidence_id"], "channel": r["channel"], "row_direction": r["direction"],
                            "abs_peak_z": abs(float(r["peak_z"])), "abs_mean_shift_z": abs(float(r.get("mean_shift_z") or 0.0)),
                            "duration_s": float(r["duration_s"]), "n_samples": int(r.get("n_samples") or 0),
                            "onset_lag_s": float(r.get("onset_lag_s") or 0.0),
                            "rank_abs_peak": absz.index(abs(float(r["peak_z"]))) + 1,
                            "rows_same_channel": chan_counts[r["channel"]], "n_gold_ivs_channel": len(giv)})
                if giv:
                    iv = isp.match_gold_interval(gch, ch, pd.Timestamp(r["t_start"]), pd.Timestamp(r["t_end"]))
                    rec["gold_start"] = str(iv["start"]); rec["gold_end"] = str(iv["end"])
                    rec["gold_dir"] = iv.get("direction") if isinstance(iv, dict) else None
                    rec["start_off_s"] = (pd.Timestamp(r["t_start"]) - iv["start"]).total_seconds()
                    rec["end_off_s"] = (pd.Timestamp(r["t_end"]) - iv["end"]).total_seconds()
            if rec["type"] == "temporal_relation":
                o = c["ordering"]
                rec.update({"tr_first": o["first"], "tr_then": o["then"],
                            "tr_first_gold": isp.norm_channel(o["first"]) in gch, "tr_then_gold": isp.norm_channel(o["then"]) in gch,
                            "gold_onset_first": sc.get("gold_onset_first"), "gold_onset_then": sc.get("gold_onset_then")})
            out.write(json.dumps(rec, default=str) + "\n"); n += 1
out.close()
print("rows", n)
