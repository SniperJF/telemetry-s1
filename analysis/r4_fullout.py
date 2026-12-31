"""Round 4: stratified (mission1/mission2/synthetic) vs plain paired event bootstrap of the FULL-output contrasts
7B LoRA (all claims) - script (all claims), fixed and strict, micro and macro. The earlier analysis loading code reused (as in r4_control.py).
usage: python r4_fullout.py ANALYSIS1_SCRIPT RESULTS_DIR OUT_JSON"""
import json, sys
import numpy as np
A1, RES, OUT = sys.argv[1:4]
src = open(A1).read().split("\nres = {}\n")[0]
src = "\n".join(('R = "%s/"' % RES) if l.startswith("R = ") else l for l in src.split("\n"))
sys.argv = [A1, "/dev/null"]; G = {"__name__": "a1"}; exec(compile(src, A1, "exec"), G)
rows, items, arrays, curve_w = G["rows"], G["items"], G["arrays"], G["curve_w"]
DETS = G["DETS"]; B = 2000; KEYS = ["micro_frozen", "micro_strict", "macro_frozen", "macro_strict"]
arms_all = sorted({a for (a, d) in rows})
print("arms", arms_all)
def ci(v, pt):
    v = np.asarray(v, float); return {"mean": float(pt), "lo": float(np.nanquantile(v, .025)), "hi": float(np.nanquantile(v, .975))}
def strata_of(e):
    p = e.split(":")[0]; return p if p.startswith("mission") else "synthetic"
res = {"arms_available": arms_all}
rng = np.random.default_rng(0); rng_s = np.random.default_rng(0)
for det in DETS:
    ev = sorted(items[("lora7", det)]); n = len(ev)
    idx = rng.choice(n, size=(B, n), replace=True)
    w = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float); w1 = np.ones((1, n))
    st = np.array([strata_of(e) for e in ev]); ws = np.zeros((B, n))
    for s_ in sorted(set(st)):
        mem = np.where(st == s_)[0]; pick = rng_s.choice(mem, size=(B, len(mem)), replace=True)
        for b in range(B): ws[b] += np.bincount(pick[b], minlength=n)
    def full(arm, wt):
        K, F, S = arrays(arm, det, ev, [0.0]); y, mif, mis, maf, mas = curve_w(K, F, S, wt)
        return dict(zip(KEYS, [mif[:, 0], mis[:, 0], maf[:, 0], mas[:, 0]]))
    out = {"n_events": n, "strata": {s_: int(np.sum(st == s_)) for s_ in sorted(set(st))}}
    L1, Lb, Ls = full("lora7", w1), full("lora7", w), full("lora7", ws)
    for arm in [a for a in ("plain", "filt_k4", "filt_sign", "base", "filt_primary") if a in arms_all and (a, det) in rows]:
        A1, Ab, As = full(arm, w1), full(arm, w), full(arm, ws)
        out[arm] = {k: {"lora7": float(L1[k][0]), "script": float(A1[k][0]), "event": ci(Lb[k] - Ab[k], L1[k][0] - A1[k][0]),
                        "stratified": ci(Ls[k] - As[k], L1[k][0] - A1[k][0])} for k in KEYS}
        print(det, arm, "strict micro %+.3f ev [%+.3f,%+.3f] strat [%+.3f,%+.3f]" % (out[arm]["micro_strict"]["event"]["mean"], out[arm]["micro_strict"]["event"]["lo"], out[arm]["micro_strict"]["event"]["hi"], out[arm]["micro_strict"]["stratified"]["lo"], out[arm]["micro_strict"]["stratified"]["hi"]))
    res[det] = out
json.dump(res, open(OUT, "w"), indent=1)
