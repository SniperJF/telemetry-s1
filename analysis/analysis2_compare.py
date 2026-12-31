"""CPU analysis 2: effect of the onset-only relaxation of strict check (c) (scripts/strict_onsetok.py) on the rebuilt test
split, table_cite+abstain. Compares the rescored file with the committed strict outputs; paired event bootstrap as in
filtered_script/compare.py (numpy default_rng(0), 2000 resamples, events where both arms have a defined precision).
usage (the GPU server): python analysis2_compare.py ONSETOK.json OUT.json
"""
import gzip, json, os, sys
from pathlib import Path
import numpy as np
def _load(p):
    p = str(p)
    return json.load(gzip.open(p) if p.endswith('.gz') else open(p))
D = Path(os.environ.get("TS1_DATA", Path(__file__).resolve().parents[1] / "data"))
new = _load(sys.argv[1])["seedavg"]
# "old" = strict scores before the check (c) order fix, as in the original analysis
old = _load(D / "scores/onset_only/strict_regen_test_before_check_c_order_fix.json.gz")["seedavg"]
base = _load(D / "scores/test/strict_base_test.json.gz")["seedavg"]
k4 = _load(D / "scores/filtered/strict_filt_test_k4.json.gz")["seedavg"]
MODELS = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct-lora-sft-v2-retrain", "Qwen2.5-7B-Instruct-lora-sft-v2-retrain"]
DETS = ["oracle", "robust_z", "lstm_telemanom"]

def boot(d):
    d = np.asarray(d, float)
    rng = np.random.default_rng(0)
    m = rng.choice(d, size=(2000, len(d)), replace=True).mean(1)
    return {"mean": float(d.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "p": float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))), "n": int(len(d))}

def pe(src, det, name, f="strict_precision"):
    g = src[f"table_cite+abstain|{det}|none|{name}"]["per_event"]
    return {e: v[f] for e, v in g.items() if v.get(f) is not None}

def mean_rate(src, det, name, f):
    g = src[f"table_cite+abstain|{det}|none|{name}"]["per_event"]
    x = [v[f] for v in g.values() if v.get(f) is not None]
    return float(np.mean(x))

def paired(a, b):
    ev = sorted(set(a) & set(b))
    return boot([a[e] - b[e] for e in ev])

out = {}
for det in DETS:
    bk = [k for k in base if f"|{det}|" in k][0].split("|")[-1]
    kk = [k for k in k4 if f"|{det}|" in k][0].split("|")[-1]
    pb_s, pk_s = pe(base, det, bk), pe(k4, det, kk)
    for m in MODELS:
        o, n = pe(old, det, m), pe(new, det, m)
        fo, fn = pe(old, det, m, "frozen_precision"), pe(new, det, m, "frozen_precision")
        assert set(fo) == set(fn) and max(abs(fo[e] - fn[e]) for e in fo) < 1e-12, "fixed precision changed"
        r = {"n_events_defined": len(n), "strict_old": boot(list(o.values())), "strict_new": boot(list(n.values())),
             "strict_new_minus_old": paired(n, o),
             "c_rate_old": mean_rate(old, det, m, "c_rate"), "c_rate_new": mean_rate(new, det, m, "c_rate"),
             "fixed": float(np.mean(list(fn.values()))), "fixed_unchanged": True,
             "vs_plain_old": paired(o, pb_s), "vs_plain_new": paired(n, pb_s)}
        if m.startswith("Qwen2.5-7B-Instruct-lora"):
            r["vs_k4_old"] = paired(o, pk_s); r["vs_k4_new"] = paired(n, pk_s)
        out[f"{det}|{m}"] = r
json.dump(out, open(sys.argv[2], "w"), indent=1)
s = lambda b: f"{b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}] p={b['p']:.3f} n={b['n']}"
for k, r in out.items():
    print(f"{k}: strict {r['strict_old']['mean']:.3f} -> {r['strict_new']['mean']:.3f} (fixed {r['fixed']:.3f}); c {r['c_rate_old']:.3f} -> {r['c_rate_new']:.3f}")
    print(f"   new-old {s(r['strict_new_minus_old'])}")
    print(f"   vs plain old {s(r['vs_plain_old'])} | new {s(r['vs_plain_new'])}")
    if "vs_k4_new" in r:
        print(f"   vs K4   old {s(r['vs_k4_old'])} | new {s(r['vs_k4_new'])}")
