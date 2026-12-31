"""Round 4: count claims whose strict label changes under the lag-tolerance sensitivity scorer, per run key
(cond|det|ablation|model|seed), for the LLM outputs (regen_test), base models (base_test) and filtered scripts.
usage: python r4_lagflips.py BASE_DIR"""
import json, sys
from collections import defaultdict
B = sys.argv[1]
pairs = [("regen_test", "rescore/kt_new/strict_regen_test.json", "r4lag/strict_regen_test.json"),
         ("base_test", "rescore/kt_new/strict_base_test.json", "r4lag/strict_base_test.json")]
pairs += [(f"filt_{v}", f"rescore/strict_filt_test_{v}_new.json", f"r4lag/strict_filt_test_{v}.json") for v in ("primary", "k4", "sign")]
out = {}; agg = defaultdict(lambda: defaultdict(int))
for name, a, b in pairs:
    o = json.load(open(f"{B}/{a}"))["claims"]; n = json.load(open(f"{B}/{b}"))["claims"]
    assert set(o) == set(n)
    for k in o:
        assert len(o[k]) == len(n[k])
        model = k.split("|")[3] if k.count("|") >= 3 else k
        g = agg[(name, k.split("|")[0], k.split("|")[1], model)]
        for x, y in zip(o[k], n[k]):
            assert x["event_id"] == y["event_id"] and x["type"] == y["type"]
            g["n"] += 1; g["n_tr"] += x["type"] == "temporal_relation"
            g["old_strict"] += x["strict_ok"]; g["new_strict"] += y["strict_ok"]
            if x["strict_ok"] and not y["strict_ok"]: g["fail_new"] += 1; g["fail_new_tr"] += x["type"] == "temporal_relation"
            if y["strict_ok"] and not x["strict_ok"]: g["pass_new"] += 1
            if x["type"] == "temporal_relation" and x["a"] and not y["a"]: g["tr_a_fail"] += 1
rows = []
for (name, cond, det, model), g in sorted(agg.items()):
    g = {**{k: 0 for k in ("fail_new", "fail_new_tr", "pass_new", "tr_a_fail")}, **g}
    rows.append({"file": name, "cond": cond, "det": det, "model": model, **g,
                 "old_micro_strict": g["old_strict"] / max(g["n"], 1), "new_micro_strict": g["new_strict"] / max(g["n"], 1)})
tot = defaultdict(int)
for r in rows:
    for k in ("n", "n_tr", "fail_new", "fail_new_tr", "pass_new", "tr_a_fail"): tot[k] += r.get(k, 0)
json.dump({"by_run_group": rows, "total": tot}, open(f"{B}/r4lag/lag_flips.json", "w"), indent=1)
print("TOTAL", dict(tot))
for r in rows:
    if r.get("fail_new") or r.get("pass_new"):
        print("%-11s %-20s %-15s %-45s n %6d tr %5d fail %4d (tr %4d) pass %d  strict %.3f -> %.3f" % (r["file"], r["cond"], r["det"], r["model"][:45], r["n"], r["n_tr"], r.get("fail_new", 0), r.get("fail_new_tr", 0), r.get("pass_new", 0), r["old_micro_strict"], r["new_micro_strict"]))
