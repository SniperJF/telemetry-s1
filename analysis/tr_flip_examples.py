"""List temporal-relation representatives whose check (c) changes between the frozen order rule (kill_test 6db6842) and the
fixed rule (deviation 2). usage: python tr_flip_examples.py --src SRC --old OLD_KT --new NEW_KT --run RUN --windows W --out OUT.json"""
import argparse, importlib.util, json, pickle, sys
from collections import Counter
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("src", "old", "new", "run", "windows", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.src)
import indep_score as isp, clustered_score as cs
from llm_claims import parse_claims
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
O = load(a.old + "/strict_scorer.py", "s_old").Strict(isp, isp.norm_channel)
N = load(a.new + "/strict_scorer.py", "s_new").Strict(isp, isp.norm_channel)
windows = pickle.loads(Path(a.windows).read_bytes())
index = {p["pid"]: p for p in json.loads((Path(a.run) / "prompts_index.json").read_text())}
cnt, ex = Counter(), []
for rawf in sorted(Path(a.run).glob("raw_*.jsonl")):
    model = rawf.stem[4:].rsplit("_seed", 1)[0]
    for line in rawf.read_text().splitlines():
        r = json.loads(line); p = index[r["pid"]]
        if not p["condition"].startswith("table_cite") or p["perturb"] != "none":
            continue
        cond = p["condition"] + ("+abstain" if p["abstain"] else "")
        w = windows[p["event_id"]]; tol = float(w["tol_s"]); known = list(w["df"].columns)
        reps = {}
        for s_ in r["samples"]:
            for c in parse_claims(s_) or []:
                k = cs.safe_claim_key(c, tol)
                if k not in reps:
                    reps[k] = c
        for c in reps.values():
            if (c.get("type") or "").strip().lower() != "temporal_relation":
                continue
            o, n = O.check_c(c, known), N.check_c(c, known)
            g = (model, cond, p["det"]); cnt[g + ("tr",)] += 1
            if o != n:
                cnt[g + ("old_pass_new_fail" if o else "old_fail_new_pass",)] += 1
                if len(ex) < 400:
                    ex.append({"model": model, "cond": cond, "det": p["det"], "event_id": p["event_id"], "text": c.get("text"),
                               "ordering": c.get("ordering"), "old_c": o, "new_c": n})
json.dump({"counts": {"|".join(k): v for k, v in sorted(cnt.items())}, "examples": ex}, open(a.out, "w"), indent=1)
for k, v in sorted(cnt.items()):
    if k[-1] != "tr" or True:
        pass
tot = Counter()
for k, v in cnt.items():
    tot[(k[0], k[3])] += v
for k, v in sorted(tot.items()):
    print(k, v)
