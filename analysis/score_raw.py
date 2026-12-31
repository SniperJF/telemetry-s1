"""Per-claim scores of a deterministic script's raw outputs (n_samples = 1) with a within-event ranking score.
Same claims as the strict scorer's clustered representatives: parse with the frozen llm_claims.parse_claims, keep the first
claim per frozen clustering key (clustered_score.safe_claim_key), eligible claims only; fixed = indep_score.score_claim,
strict = fixed and kill_test/strict_scorer.Strict checks a, b, c (6db6842).
Ranking score ("agreement" field, so kill_test/matched_yield.py can threshold it unchanged): observations are ranked within
the event by |peak z| (= |magnitude_z|, the row's peak z), strongest first, rank r -> score 1/r; a temporal relation is placed
right after the weaker of its two cited rows (score 1/(r_weaker + 0.5)). Thresholding the score at 1/m keeps the top m
observations of every event (plus any temporal relation whose two rows are both kept).
usage: python score_raw.py --src SRC --kt KT --run RAWDIR --events E --windows W --tables T --arm NAME --out OUT.jsonl"""
import argparse, json, pickle, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("src", "kt", "run", "events", "windows", "tables", "arm", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.src); sys.path.insert(0, a.kt)
import indep_score as isp, clustered_score as cs
from llm_claims import parse_claims
from strict_scorer import Strict
S = Strict(isp, isp.norm_channel)
events = {e["event_id"]: e for e in json.loads(Path(a.events).read_text())}
windows = pickle.loads(Path(a.windows).read_bytes())
tables = json.loads(Path(a.tables).read_text())
index = {p["pid"]: p for p in json.loads((Path(a.run) / "prompts_index.json").read_text())}
out = open(a.out, "w"); n = 0
for rawf in sorted(Path(a.run).glob("raw_*.jsonl")):
    for line in rawf.read_text().splitlines():
        r = json.loads(line); p = index[r["pid"]]; eid = p["event_id"]; det = p["det"]
        w = windows[eid]; tol = float(w["tol_s"]); rows = tables.get(f"{eid}|{det}") or []; known = list(w["df"].columns)
        reps = {}
        for c in parse_claims(r["samples"][0]) or []:
            k = cs.safe_claim_key(c, tol)
            if k not in reps:
                reps[k] = c
        recs = []
        for c in reps.values():
            sc = isp.score_claim(c, events[eid].get("intervals") or [], w["df"], w["baseline_end"], tol)
            if not sc.get("eligible"):
                continue
            fa, fb, fc = S.check_a(c, rows), S.check_b(c, rows), S.check_c(c, known)
            fok = sc.get("fully_correct") is True
            recs.append({"arm": a.arm, "detector": det, "seed": "seed0", "event_id": eid, "type": sc.get("type"),
                         "absz": abs(float(c["magnitude_z"])) if c.get("magnitude_z") is not None else None,
                         "ids": c.get("evidence_ids") or [], "frozen_ok": fok, "a": bool(fa), "b": bool(fb), "c": bool(fc),
                         "strict_ok": bool(fok and fa and fb and fc)})
        obs = sorted([x for x in recs if x["type"] == "observation"], key=lambda x: -x["absz"])
        rank_of_id = {}
        for i, x in enumerate(obs):
            x["rank"] = i + 1; x["agreement"] = 1.0 / (i + 1)
            for e in x["ids"]:
                rank_of_id.setdefault(e, i + 1)
        for x in recs:
            if x["type"] != "observation":
                rr = [rank_of_id.get(e, len(obs)) for e in x["ids"]] or [len(obs)]
                x["rank"] = max(rr) + 0.5; x["agreement"] = 1.0 / x["rank"]
            out.write(json.dumps(x) + "\n"); n += 1
out.close(); print("claims", n)
