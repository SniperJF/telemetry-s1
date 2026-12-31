"""Paired event-bootstrap comparisons for the filtered-script baseline (same method as kill_test/paired_diff.py /
Table 2: per-event precision averaged over seeds; events where both arms have a defined precision; B = 2000, numpy
default_rng(0), percentile 95% CI). Also writes per-window and per-claim files.
usage: python compare.py --work WORK --kt KT_WORK --variants primary,k4,sign --outdir OUT"""
import argparse, csv, gzip, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--kt", required=True)
ap.add_argument("--variants", default="primary,k4,sign"); ap.add_argument("--outdir", required=True)
a = ap.parse_args()
OUT = Path(a.outdir); OUT.mkdir(parents=True, exist_ok=True)
DETS = ["oracle", "robust_z", "lstm_telemanom"]
COND = "table_cite+abstain"
LORA7, LORA3 = "Qwen2.5-7B-Instruct-lora-sft-v2-retrain", "Qwen2.5-3B-Instruct-lora-sft-v2-retrain"
P3, P7 = "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"


def boot(d, B=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975)), "n": int(len(d)),
            "p_two_sided": float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))}


def J(p):
    return json.load(open(p))


fz = {"plain": J(f"{a.kt}/frozen_base_test.json")["seedavg"], "llm": J(f"{a.kt}/frozen_regen_test.json")["seedavg"]}
stj = {"plain": J(f"{a.kt}/strict_base_test.json"), "llm": J(f"{a.kt}/strict_regen_test.json")}
st = {k: v["seedavg"] for k, v in stj.items()}
names = {"primary": "det_filtered_script", "k4": "det_filtered_script_k4", "sign": "det_filtered_script_sign"}
for v in a.variants.split(","):
    fz[v] = J(f"{a.work}/frozen_filt_test_{v}.json")["seedavg"]
    stj[v] = J(f"{a.work}/strict_filt_test_{v}.json"); st[v] = stj[v]["seedavg"]


def pe(src, model, det, scorer):
    key = f"{COND}|{det}|none|{model}"
    if scorer == "fixed":
        d = fz[src][key]["per_event"]; return {e: x["claim_precision"] for e, x in d.items()}, {e: x["claims_per_event"] for e, x in d.items()}
    d = st[src][key]["per_event"]; return {e: x["strict_precision"] for e, x in d.items()}, {e: x["n_eligible"] for e, x in d.items()}


ARMS = {"plain": ("plain", "det_python_baseline"), "lora7": ("llm", LORA7), "lora3": ("llm", LORA3), "p3": ("llm", P3), "p7": ("llm", P7)}
for v in a.variants.split(","):
    ARMS["filt_" + v] = (v, names[v])


def paired(x, y, det, scorer):  # mean over common events of x - y
    px, _ = pe(*ARMS[x], det, scorer); py, _ = pe(*ARMS[y], det, scorer)
    common = [e for e in sorted(set(px) & set(py)) if px[e] is not None and py[e] is not None]
    r = boot([px[e] - py[e] for e in common]); r["x_on_common"] = float(np.mean([px[e] for e in common])); r["y_on_common"] = float(np.mean([py[e] for e in common]))
    return r


def marginal(x, det, scorer):
    p, y = pe(*ARMS[x], det, scorer)
    vals = [v for v in p.values() if v is not None]
    return {"mean": float(np.mean(vals)), "n_defined": len(vals), "n_items": len(p), "coverage": len(vals) / len(p),
            "yield": float(np.mean(list(y.values())))}


res = {"method": __doc__, "marginal": {}, "paired": {}}
for det in DETS:
    for sc in ("fixed", "strict"):
        for arm in ARMS:
            res["marginal"][f"{arm}|{det}|{sc}"] = marginal(arm, det, sc)
        pairs = [("lora7", "plain"), ("lora3", "plain"), ("p3", "plain"), ("p7", "plain")]
        for v in a.variants.split(","):
            f = "filt_" + v
            pairs += [(f, "plain"), ("lora7", f), ("lora3", f), ("p3", f), ("p7", f)]
        for x, y in pairs:
            res["paired"][f"{x}-{y}|{det}|{sc}"] = paired(x, y, det, sc)
json.dump(res, open(OUT / "filtered_script_comparisons.json", "w"), indent=1)

# per-window CSV: filtered (each variant), plain, 7B LoRA; fixed and strict precision + yield, same test windows
evs = sorted(set().union(*[set(pe(*ARMS["plain"], d, "fixed")[0]) for d in DETS]))
with open(OUT / "per_window_precision.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["event_id", "detector", "arm", "fixed_precision", "strict_precision", "fixed_yield", "strict_n_eligible"])
    for det in DETS:
        for arm in ["plain", "lora7"] + ["filt_" + v for v in a.variants.split(",")]:
            fp, fy = pe(*ARMS[arm], det, "fixed"); sp, sy = pe(*ARMS[arm], det, "strict")
            for e in sorted(fp):
                w.writerow([e, det, arm, fp[e], sp.get(e), fy[e], sy.get(e)])
# per-claim JSONL (clustered eligible claims with frozen_ok / a / b / c / strict_ok)
with gzip.open(OUT / "per_claim_scores.jsonl.gz", "wt") as f:
    for arm in ["plain", "lora7"] + ["filt_" + v for v in a.variants.split(",")]:
        src, model = ARMS[arm]
        for g, rows in stj[src]["claims"].items():
            parts = g.split("|")
            if parts[0] != COND or parts[3] != model:
                continue
            for r in rows:
                f.write(json.dumps({"arm": arm, "detector": parts[1], "seed": parts[4], **r}) + "\n")
fmt = lambda r: f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] n={r['n']}"
for det in DETS:
    for sc in ("fixed", "strict"):
        print(det, sc, "| 7B-plain", fmt(res["paired"][f"lora7-plain|{det}|{sc}"]))
        for v in a.variants.split(","):
            print("   ", v, "filt-plain", fmt(res["paired"][f"filt_{v}-plain|{det}|{sc}"]), "| 7B-filt", fmt(res["paired"][f"lora7-filt_{v}|{det}|{sc}"]),
                  "| filt marg %.3f cov %.3f yld %.2f" % tuple(res["marginal"][f"filt_{v}|{det}|{sc}"][k] for k in ("mean", "coverage", "yield")))
