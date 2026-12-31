"""Round 5: per-claim records for an LLM run (clustered representatives exactly as kill_test/strict_scorer.py), with the cited
evidence ids and claim-level fields so a learned ranker can be fitted on the LoRA's own claims. Labels = fixed / strict verdicts.
usage: python lora_claims.py --src SRC --kt KT --run RUN --events E --windows W --tables T --model M --cond C --out OUT.jsonl"""
import argparse, json, pickle, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("src", "kt", "run", "events", "windows", "tables", "model", "cond", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--dets", default="")  # optional comma list of detectors to keep (default: all)
a = ap.parse_args()
sys.path.insert(0, a.src); sys.path.insert(0, a.kt)
import run_scale as rs, clustered_score as cs, indep_score as isp
from strict_scorer import Strict
S = Strict(isp, isp.norm_channel)
events = json.loads(Path(a.events).read_text())
ds = {e["event_id"]: e.get("dataset") for e in events}
windows = pickle.loads(Path(a.windows).read_bytes())
tables = json.loads(Path(a.tables).read_text())
index = {p["pid"]: p for p in json.loads((Path(a.run) / "prompts_index.json").read_text())}
out = open(a.out, "w"); n = 0
for rawf in sorted(Path(a.run).glob(f"raw_{a.model}_seed*.jsonl")):
    model, seed = rawf.stem[4:].rsplit("_seed", 1); seed = int(seed)
    prompts, texts = [], []
    for line in rawf.read_text().splitlines():
        if not line.strip(): continue
        r = json.loads(line); p = dict(index[r["pid"]])
        cond = p["condition"] + ("+abstain" if p["abstain"] else "")
        if cond != a.cond or p["perturb"] != "none": continue
        if a.dets and p["det"] not in a.dets.split(","): continue
        p["tol_s"] = float(windows[p["event_id"]]["tol_s"]); prompts.append(p)
        s = r["samples"]; texts.append(s if isinstance(s, list) else [s])
    if not prompts: continue
    n_samples = max(len(t) for t in texts)
    _, clustered = rs.score_samples(prompts, texts, events, windows, model, seed, n_samples)
    det_of = {(p["event_id"], cs.group_name(p, model, seed)): p["det"] for p in prompts}
    for g, keys in clustered.items():
        for k, items in keys.items():
            it = items[0]; sc = it["score"]
            if not sc.get("eligible"): continue
            c = it["claim"]; eid = it["event_id"]; det = det_of[(eid, g)]
            rows = tables.get(f"{eid}|{det}") or []; known = list(windows[eid]["df"].columns)
            fa, fb, fc = S.check_a(c, rows), S.check_b(c, rows), S.check_c(c, known)
            fok = sc.get("fully_correct") is True
            mz = c.get("magnitude_z")
            try: mz = abs(float(mz)) if mz is not None else None
            except Exception: mz = None
            out.write(json.dumps({"arm": "lora7", "detector": det, "seed": f"seed{seed}", "event_id": eid, "type": sc.get("type"),
                "agreement": float(it.get("agreement", 0.0)), "n_samples": n_samples, "ids": c.get("evidence_ids") or [],
                "claim_absz": mz, "n_ids": len(c.get("evidence_ids") or []), "dataset": ds.get(eid),
                "frozen_ok": fok, "a": bool(fa), "b": bool(fb), "c": bool(fc), "strict_ok": bool(fok and fa and fb and fc)}) + "\n"); n += 1
out.close(); print("claims", n)
