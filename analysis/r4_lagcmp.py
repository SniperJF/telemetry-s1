"""Round 4: lag-tolerance sensitivity. Relabel the round-4 ranker claim files with the lag-check strict labels (line-aligned
with the per-claim files of each base script) and summarise claim flips, Holm-24 and filtered-table changes.
usage: python r4_lagcmp.py BASE_DIR"""
import json, gzip, sys, os, shutil
from collections import Counter
B = sys.argv[1]; L = f"{B}/r4lag"; os.makedirs(f"{L}/rankers", exist_ok=True); os.makedirs(f"{L}/r3claims", exist_ok=True)
rep = {}
# 1. per-claim flips in the per-claim score file (all arms: LLM conditions and scripts)
old = [json.loads(l) for l in gzip.open(f"{B}/rescore/results_new/per_claim_scores.jsonl.gz", "rt")]
new = [json.loads(l) for l in gzip.open(f"{L}/results/per_claim_scores.jsonl.gz", "rt")]
assert len(old) == len(new)
fl = Counter(); tot = Counter(); trn = Counter()
for o, n in zip(old, new):
    assert o["event_id"] == n["event_id"] and o["type"] == n["type"] and o["arm"] == n["arm"]
    k = (o["arm"], o["detector"]); tot[k] += 1
    if o["type"] == "temporal_relation": trn[k] += 1
    if o["strict_ok"] != n["strict_ok"]: fl[(k, o["type"], o["strict_ok"], n["strict_ok"])] += 1
rep["per_claim_file"] = {"n_claims": len(old), "n_flips": sum(fl.values()),
    "flips": [{"arm": k[0][0], "detector": k[0][1], "type": k[1], "old_strict": k[2], "new_strict": k[3], "n": v, "n_arm_claims": tot[k[0]], "n_arm_tr": trn[k[0]]} for k, v in sorted(fl.items(), key=lambda x: -x[1])]}
# 2. script claim files (plain / K=4 / sign) and ranker relabel
for b in ["plain", "filt_k4", "filt_sign"]:
    o = [json.loads(l) for l in open(f"{B}/rescore/my_new/claims_{b}.jsonl")]; n = [json.loads(l) for l in open(f"{L}/my/claims_{b}.jsonl")]
    assert len(o) == len(n)
    c = Counter((x["detector"], x["type"], x["strict_ok"], y["strict_ok"]) for x, y in zip(o, n) if x["strict_ok"] != y["strict_ok"])
    rep[f"script_{b}"] = {"n": len(o), "flips": [{"detector": k[0], "type": k[1], "old": k[2], "new": k[3], "n": v} for k, v in c.items()]}
    shutil.copy(f"{L}/my/claims_{b}.jsonl", f"{L}/r3claims/claims_{b}.jsonl")
    for rk in ["absz", "lr", "gbm", "sign", "heur"]:
        rr = [json.loads(l) for l in open(f"{B}/r4/rankers/claims_{rk}_{b}.jsonl")]
        assert len(rr) == len(n)
        with open(f"{L}/rankers/claims_{rk}_{b}.jsonl", "w") as f:
            for r, y in zip(rr, n):
                assert r["event_id"] == y["event_id"] and r["type"] == y["type"] and r.get("absz") == y.get("absz")
                for k in ("frozen_ok", "a", "b", "c", "strict_ok"): r[k] = y[k]
                f.write(json.dumps(r) + "\n")
for b in ["filt_k1", "filt_k2", "filt_k3"]:  # not lag-rescored; used only for round-3 coverage targets (coverage does not depend on labels)
    shutil.copy(f"{B}/rescore/my_new/claims_{b}.jsonl", f"{L}/r3claims/claims_{b}.jsonl")
# 3. Holm-24
ho = json.load(open(f"{B}/rescore/results_new/holm_24_per_scorer.json")); hn = json.load(open(f"{L}/results/holm_24_per_scorer.json"))
hc = []
for sc in ho:
    for x, y in zip(ho[sc], hn[sc]):
        assert (x["cond"], x["det"], x["model"]) == (y["cond"], y["det"], y["model"])
        if x["holm_sig"] != y["holm_sig"] or abs(x["diff"] - y["diff"]) > 0.0005:
            hc.append({"scorer": sc, "cond": x["cond"], "det": x["det"], "model": x["model"], "old_diff": x["diff"], "new_diff": y["diff"],
                       "old_holm_sig": x["holm_sig"], "new_holm_sig": y["holm_sig"], "new_p_holm": y["p_holm"]})
rep["holm_24"] = {"n_tests": sum(len(v) for v in ho.values()), "n_sig_old": {sc: sum(x["holm_sig"] for x in ho[sc]) for sc in ho},
                  "n_sig_new": {sc: sum(x["holm_sig"] for x in hn[sc]) for sc in hn}, "changed": hc}
# 4. filtered-script comparison table: numeric leaves that move
def leaves(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items(): yield from leaves(v, f"{p}/{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d): yield from leaves(v, f"{p}[{i}]")
    else: yield p, d
fo = dict(leaves(json.load(open(f"{B}/rescore/results_new/filtered_script_comparisons.json"))))
fn = dict(leaves(json.load(open(f"{L}/results/filtered_script_comparisons.json"))))
ch = [(k, fo[k], fn.get(k)) for k in fo if isinstance(fo[k], (int, float)) and not isinstance(fo[k], bool) and isinstance(fn.get(k), (int, float)) and abs(fo[k] - fn[k]) > 0.0005]
sg = [(k, fo[k], fn.get(k)) for k in fo if isinstance(fo[k], bool) and fo[k] != fn.get(k)]
rep["filtered_table"] = {"n_numeric_changed": len(ch), "max_abs_change": max([abs(a - b) for _, a, b in ch], default=0.0),
                         "changed": [{"key": k, "old": a, "new": b} for k, a, b in sorted(ch, key=lambda x: -abs(x[1] - x[2]))[:40]],
                         "bool_flips": [{"key": k, "old": a, "new": b} for k, a, b in sg]}
json.dump(rep, open(f"{L}/lag_comparison.json", "w"), indent=1)
print(json.dumps({k: (v if k != "per_claim_file" else {**v, "flips": v["flips"][:15]}) for k, v in rep.items() if k != "filtered_table"}, indent=0)[:6000])
print("filtered:", rep["filtered_table"]["n_numeric_changed"], rep["filtered_table"]["max_abs_change"], json.dumps(rep["filtered_table"]["changed"][:12]), rep["filtered_table"]["bool_flips"][:10])
