"""Check (c) failure reasons of the regenerated model outputs (table_cite+abstain, rebuilt test split), on the clustered
representative claims the strict scorer uses (first item per (prompt, claim_key); eligibility as in the frozen scorer).
Quantifies the 'onset-only' share: an observation whose sentence gives only timestamps equal (at minute precision) to the
JSON start while the JSON end differs. usage: python c_breakdown.py --src SRC --kt KT --run RUN --windows W --out OUT.json"""
import argparse, json, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("src", "kt", "run", "windows", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.src); sys.path.insert(0, a.kt)
import indep_score as isp, clustered_score as cs
from llm_claims import parse_claims
from strict_scorer import Strict, minute, Z_RE1, Z_RE2
S = Strict(isp, isp.norm_channel)
windows = pickle.loads(Path(a.windows).read_bytes())
index = {p["pid"]: p for p in json.loads((Path(a.run) / "prompts_index.json").read_text())}

def reason(c, known):
    ct = (c.get("type") or "").lower()
    if ct == "temporal_relation":
        return "temporal_relation: channel/order text mismatch"
    if ct != "observation":
        return f"other type ({ct})"
    text = str(c.get("text") or "")
    p = isp.parse_free_text(text, known)
    ch = S.nc(c.get("channel")); pch = [S.nc(x) for x in p["channels"]]
    if not pch or ch not in pch:
        return "channel not named in sentence"
    times = isp.ISO_RE.findall(text)
    if not times:
        return "no timestamp in sentence"
    ts, te = isp._ts(c.get("t_start")), isp._ts(c.get("t_end"))
    if ts is None:
        return "JSON start unparseable"
    te = te or ts
    t0, t1 = isp._ts(times[0]), isp._ts(times[-1])
    if t0 is None or t1 is None:
        return "sentence timestamp unparseable"
    if minute(t0) != minute(ts):
        return "first sentence timestamp != JSON start"
    if minute(t1) != minute(te):
        if all(isp._ts(x) is not None and minute(isp._ts(x)) == minute(ts) for x in times):
            return "ONSET-ONLY: sentence gives only the start time"
        return "last sentence timestamp != JSON end (other)"
    if p["direction"] is not None and p["direction"] != c.get("direction"):
        return "direction word != JSON direction"
    zs = Z_RE1.findall(text) or Z_RE2.findall(text)
    if zs:
        return "stated z != JSON magnitude"
    return "unclassified"

res = {}
for rawf in sorted(Path(a.run).glob("raw_*.jsonl")):
    model, seed = rawf.stem[4:].rsplit("_seed", 1)
    for line in rawf.read_text().splitlines():
        r = json.loads(line); p = index[r["pid"]]
        if not (p["condition"] == "table_cite" and p["abstain"] and p["perturb"] == "none"):
            continue
        w = windows[p["event_id"]]; tol = float(w["tol_s"]); known = list(w["df"].columns)
        reps = {}
        for s in r["samples"]:
            for c in (parse_claims(s) or []):
                k = cs.safe_claim_key(c, tol)
                if k not in reps:
                    reps[k] = c
        for k, c in reps.items():
            ct = (c.get("type") or "").strip().lower()
            if ct == "abstain" or (ct == "root_cause_hypothesis" and c.get("hedged")):
                continue  # not eligible
            g = res.setdefault(f"{model}|{p['det']}", Counter())
            g["eligible"] += 1
            if not S.check_c(c, known):
                g["c_fail"] += 1; g[reason(c, known)] += 1
out = {}
for g, cnt in sorted(res.items()):
    n = cnt["c_fail"]
    out[g] = {"eligible": cnt["eligible"], "c_fail": n, "c_pass_rate": 1 - n / cnt["eligible"],
              "reasons": {k: {"n": v, "share_of_c_fail": v / n if n else None} for k, v in cnt.most_common() if k not in ("eligible", "c_fail")}}
    top = list(out[g]["reasons"].items())[:4]
    print(g, "elig", cnt["eligible"], "c_fail", n, "|", "; ".join(f"{k}: {v['n']} ({100*v['share_of_c_fail']:.1f}%)" for k, v in top))
json.dump(out, open(a.out, "w"), indent=1)
