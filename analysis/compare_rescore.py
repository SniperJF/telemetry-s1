"""Old (frozen check-c order rule, 6db6842) vs new (deviation 2) vs pre-capitalisation-fix (18704cf) strict scores.
usage: python compare_rescore.py RESCORE_DIR OLD_KT_DIR OLD_WORK_DIR OLD_RESULTS_DIR OUT.json"""
import json, sys
from collections import Counter
R, OK, OW, ORES, OUT = sys.argv[1:6]
J = lambda p: json.load(open(p))
res = {}
# 1. claim-level flips of strict_ok (and c) per arm; claims are listed in the same deterministic order by every run
def flips(old, new, tag):
    out = {}
    for g in old["claims"]:
        a, b = old["claims"][g], new["claims"][g]
        assert len(a) == len(b), g
        c = Counter()
        for x, y in zip(a, b):
            assert x.get("event_id") == y.get("event_id") and x.get("type") == y.get("type") and x.get("frozen_ok") == y.get("frozen_ok"), g
            c["n"] += 1
            if x.get("type") == "temporal_relation": c["tr"] += 1
            if x.get("c") != y.get("c"): c["c_" + ("pass_to_fail" if x.get("c") else "fail_to_pass")] += 1
            if x.get("strict_ok") != y.get("strict_ok"): c["strict_" + ("pass_to_fail" if x.get("strict_ok") else "fail_to_pass")] += 1
        out[g] = dict(c)
    return out
pairs = {"llm_new_vs_old": (f"{OK}/strict_regen_test.json", f"{R}/strict_regen_test_new.json"),
         "plain_new_vs_old": (f"{OK}/strict_base_test.json", f"{R}/strict_base_test_new.json"),
         "llm_precap_vs_old": (f"{OK}/strict_regen_test.json", f"{R}/strict_regen_test_precap.json"),
         "plain_precap_vs_old": (f"{OK}/strict_base_test.json", f"{R}/strict_base_test_precap.json")}
for v in ("primary", "k1", "k2", "k3", "k4", "sign"):
    pairs[f"filt_{v}_new_vs_old"] = (f"{OW}/strict_filt_test_{v}.json", f"{R}/strict_filt_test_{v}_new.json")
res["claim_flips"] = {}
for k, (o, n) in pairs.items():
    try:
        res["claim_flips"][k] = flips(J(o), J(n), k)
    except FileNotFoundError as e:
        res["claim_flips"][k] = str(e)
tot = {}
for k, v in res["claim_flips"].items():
    if isinstance(v, str): print(k, v); continue
    t = Counter()
    for g, c in v.items(): t.update(c)
    tot[k] = dict(t); print(k, dict(t))
res["claim_flip_totals"] = tot
# 2. Holm 24 tests: old vs new vs precap
ho, hn, hp = J(f"{ORES}/holm_24_per_scorer.json"), J(f"{R}/results_new/holm_24_per_scorer.json"), J(f"{R}/results_new/holm_24_per_scorer_precap.json")
rows = []
for sc in ("strict",):
    for a, b, c in zip(ho[sc], hn[sc], hp[sc]):
        assert (a["cond"], a["det"], a["model"]) == (b["cond"], b["det"], b["model"]) == (c["cond"], c["det"], c["model"])
        rows.append({"cond": a["cond"], "det": a["det"], "model": a["model"], "n": a["n"],
                     "old": [a["diff"], a["lo"], a["hi"], a["p_holm"]], "new": [b["diff"], b["lo"], b["hi"], b["p_holm"]],
                     "precap": [c["diff"], c["lo"], c["hi"], c["p_holm"]],
                     "sign_change": (a["diff"] > 0) != (b["diff"] > 0), "unadj_sig_change": a["unadj_sig"] != b["unadj_sig"],
                     "holm_sig_change": a["holm_sig"] != b["holm_sig"], "old_holm_sig": a["holm_sig"], "new_holm_sig": b["holm_sig"],
                     "precap_holm_sig": c["holm_sig"]})
res["table2_strict_24"] = rows
print("max |new-old| diff", max(abs(r["new"][0] - r["old"][0]) for r in rows), "sign changes", sum(r["sign_change"] for r in rows),
      "unadj sig changes", sum(r["unadj_sig_change"] for r in rows), "holm sig changes", sum(r["holm_sig_change"] for r in rows))
print("cap fix: max |old-precap|", max(abs(r["old"][0] - r["precap"][0]) for r in rows), "holm sig changes precap->old",
      sum(r["precap_holm_sig"] != r["old_holm_sig"] for r in rows))
for r in rows:
    if abs(r["new"][0] - r["old"][0]) > 0.002 or r["holm_sig_change"] or r["precap_holm_sig"] != r["old_holm_sig"] or abs(r["old"][0]-r["precap"][0])>0.004:
        print(" ", r["cond"], r["det"], r["model"][7:], "old %+.3f [%+.3f,%+.3f] h%.3f" % tuple(r["old"]), "| new %+.3f [%+.3f,%+.3f] h%.3f" % tuple(r["new"]),
              "| precap %+.3f [%+.3f,%+.3f] h%.3f" % tuple(r["precap"]))
# 3. filtered-script comparisons, strict
fo, fn = J(f"{ORES}/filtered_script_comparisons.json"), J(f"{R}/results_new/filtered_script_comparisons.json")
res["filtered_strict"] = {}
for k in fo["paired"]:
    if not k.endswith("|strict"): continue
    a, b = fo["paired"][k], fn["paired"][k]
    res["filtered_strict"][k] = {"old": [a["mean"], a["lo"], a["hi"]], "new": [b["mean"], b["lo"], b["hi"]], "n": a["n"],
                                 "sig_change": (a["lo"] > 0 or a["hi"] < 0) != (b["lo"] > 0 or b["hi"] < 0), "sign_change": (a["mean"] > 0) != (b["mean"] > 0)}
mx = max(abs(v["new"][0] - v["old"][0]) for v in res["filtered_strict"].values())
print("filtered strict: max |new-old|", mx, "sig changes", sum(v["sig_change"] for v in res["filtered_strict"].values()),
      "sign changes", sum(v["sign_change"] for v in res["filtered_strict"].values()))
for k, v in res["filtered_strict"].items():
    if abs(v["new"][0] - v["old"][0]) > 0.0015 or v["sig_change"]:
        print(" ", k, "old %+.3f [%+.3f,%+.3f]" % tuple(v["old"]), "new %+.3f [%+.3f,%+.3f]" % tuple(v["new"]))
res["marginal_strict"] = {k: {"old": fo["marginal"][k]["mean"], "new": fn["marginal"][k]["mean"]} for k in fo["marginal"] if k.endswith("|strict")}
json.dump(res, open(OUT, "w"), indent=1)
