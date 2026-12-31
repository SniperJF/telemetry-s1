"""Gold-free row features for script claims (round-4 script rankers). Joins each claim of a score_raw.py claims file with
the evidence-table row(s) it cites. Only table fields are used (no gold, no scorer field) as features; frozen_ok/strict_ok
are kept as labels.
usage: python ranker_feats.py --claims CLAIMS.jsonl --tables T --events E --out OUT.jsonl"""
import argparse, json, math
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("claims", "tables", "events", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
tables = json.loads(Path(a.tables).read_text())
ds = {e["event_id"]: e.get("dataset") for e in json.loads(Path(a.events).read_text())}
def rowfeats(rows):
    """per evidence id: features relative to the event's table"""
    absz = sorted([abs(float(r["peak_z"])) for r in rows], reverse=True)
    ons = sorted([float(r.get("onset_lag_s") or 0.0) for r in rows])
    chans = []
    for r in sorted(rows, key=lambda r: float(r.get("onset_lag_s") or 0.0)):
        if r["channel"] not in chans: chans.append(r["channel"])
    cnt = {}
    for r in rows: cnt[r["channel"]] = cnt.get(r["channel"], 0) + 1
    out = {}
    for r in rows:
        pz, ms = float(r["peak_z"]), float(r.get("mean_shift_z") or 0.0)
        out[r["evidence_id"]] = {
            "abs_peak_z": abs(pz), "abs_mean_shift_z": abs(ms),
            "shift_ratio": abs(ms) / max(abs(pz), 1e-9),
            "sign_agree": 1.0 if (pz > 0) == (ms > 0) and ms != 0 else 0.0,
            "mixed": 1.0 if r["direction"] == "mixed" else 0.0,
            "duration_s": float(r["duration_s"]), "n_samples": float(r.get("n_samples") or 0),
            "onset_lag_s": float(r.get("onset_lag_s") or 0.0),
            "onset_rank": ons.index(float(r.get("onset_lag_s") or 0.0)) + 1,
            "rank_abs_peak": absz.index(abs(pz)) + 1, "channel_rank": chans.index(r["channel"]) + 1,
            "rows_same_channel": cnt[r["channel"]], "n_rows": len(rows), "n_channels": len(chans)}
    return out
n = 0
with open(a.out, "w") as f:
    cache = {}
    for l in open(a.claims):
        d = json.loads(l)
        key = f"{d['event_id']}|{d['detector']}"
        if key not in cache:
            cache = {key: rowfeats(tables.get(key) or [])}
        rf = cache[key]
        d["dataset"] = ds.get(d["event_id"])
        d["row_feats"] = [rf[i] for i in d.get("ids") or [] if i in rf]
        f.write(json.dumps(d) + "\n"); n += 1
print("claims", n)
