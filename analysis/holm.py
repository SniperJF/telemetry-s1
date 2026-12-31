"""Holm correction over the 24 paired model-vs-plain-script tests per scorer (2 conditions x 4 models x 3 detectors,
rebuilt test split), with two-sided bootstrap p-values from the same resamples as the intervals (B = 2000, default_rng(0));
p = 2 * min(share of resampled means <= 0, share >= 0), and a p of 0 replaced by 1/2000 (the paper's ablation convention).
usage: python holm.py --kt KT_WORK --out OUT.json"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--kt", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
fz = json.load(open(f"{a.kt}/frozen_regen_test.json"))["seedavg"]; fb = json.load(open(f"{a.kt}/frozen_base_test.json"))["seedavg"]
sz = json.load(open(f"{a.kt}/strict_regen_test.json"))["seedavg"]; sb = json.load(open(f"{a.kt}/strict_base_test.json"))["seedavg"]
MODELS = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct-lora-sft-v2-retrain", "Qwen2.5-7B-Instruct-lora-sft-v2-retrain"]
out = {}
for scorer, L, Bs, key in (("fixed", fz, fb, "claim_precision"), ("strict", sz, sb, "strict_precision")):
    tests = []
    for cond in ("table_cite+abstain", "table_cite"):
        for det in ("oracle", "robust_z", "lstm_telemanom"):
            bpe = Bs[f"table_cite+abstain|{det}|none|det_python_baseline"]["per_event"]
            for m in MODELS:
                lpe = L[f"{cond}|{det}|none|{m}"]["per_event"]
                common = [e for e in sorted(set(bpe) & set(lpe)) if bpe[e].get(key) is not None and lpe[e].get(key) is not None]
                d = np.array([lpe[e][key] - bpe[e][key] for e in common])
                rng = np.random.default_rng(0)
                mm = rng.choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
                p = 2 * min((mm <= 0).mean(), (mm >= 0).mean()); p = max(min(p, 1.0), 1 / 2000)
                tests.append({"cond": cond, "det": det, "model": m, "n": len(d), "diff": float(d.mean()),
                              "lo": float(np.quantile(mm, .025)), "hi": float(np.quantile(mm, .975)), "p": float(p)})
    order = np.argsort([t["p"] for t in tests]); k = len(tests); run = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (k - rank) * tests[i]["p"]); run = max(run, adj); tests[i]["p_holm"] = run
    for t in tests:
        t["unadj_sig"] = t["lo"] > 0 or t["hi"] < 0; t["holm_sig"] = t["p_holm"] < 0.05
    out[scorer] = tests
    print(scorer, "unadjusted CI excl 0:", sum(t["unadj_sig"] for t in tests), "| Holm<0.05:", sum(t["holm_sig"] for t in tests))
    for t in tests:
        if t["unadj_sig"] != t["holm_sig"] or "7B-Instruct-lora" in t["model"]:
            print("  ", t["cond"], t["det"], t["model"].replace("Qwen2.5-", "").replace("-Instruct-lora-sft-v2-retrain", "+LoRA").replace("-Instruct", ""),
                  "n", t["n"], "%+.3f [%+.3f, %+.3f] p %.4f holm %.4f" % (t["diff"], t["lo"], t["hi"], t["p"], t["p_holm"]), "SIG" if t["holm_sig"] else "ns")
json.dump(out, open(a.out, "w"), indent=1)
