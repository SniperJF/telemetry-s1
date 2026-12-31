"""Matched-yield CONTROL (the authors, 2026-12-30): the scripts are thinned by their own score, |peak z| rank within the event,
to the same claims-per-event target, and compared with the 7B LoRA thinned by 8-sample agreement.
Reuses the earlier matched-yield analysis script analysis1_matched_yield.py unchanged: its loading code, arrays(), curve_w() and at_yield_vec(),
which wrap kill_test/matched_yield.py @ 8b2f388. The bootstrap draws are identical (numpy default_rng(0), B = 2000, one
draw per detector in the order oracle, robust_z, lstm_telemanom), so the LoRA side reproduces the earlier analysis's numbers exactly (asserted).
Script ranking: see filtered_script/score_raw.py ("agreement" field = 1/rank by |peak z|; temporal relation after its weaker row).
usage: python matched_yield_control.py ANALYSIS1_SCRIPT MY_CLAIMS_DIR ANALYSIS1_JSON OUT_DIR"""
import csv, json, sys
from collections import defaultdict
import numpy as np
A1, MYDIR, A1JSON, OUTDIR = sys.argv[1:5]
src = open(A1).read()
pre = src.split("\nres = {}\n")[0]
sys.argv = [A1, "/dev/null"]
G = {"__name__": "a1"}
exec(compile(pre, A1, "exec"), G)
rows, items, arrays, curve_w, at_yield_vec, my = G["rows"], G["items"], G["arrays"], G["curve_w"], G["at_yield_vec"], G["my"]
DETS = G["DETS"]
ARMS = ["filt_k1", "filt_k2", "filt_k3", "filt_k4", "filt_sign", "plain"]
for a in ARMS:
    for l in open(f"{MYDIR}/claims_{a}.jsonl"):
        d = json.loads(l)
        rows[("rk_" + a, d["detector"])][0].append(d)
a1 = json.load(open(A1JSON))
KEYS = ["micro_frozen", "micro_strict", "macro_frozen", "macro_strict"]
rng = np.random.default_rng(0)
B = 2000
res, csvrows = {}, []

def ci(v, pt):
    return {"mean": float(pt), "lo": float(np.nanquantile(v, .025)), "hi": float(np.nanquantile(v, .975)), "n_boot_defined": int(np.sum(~np.isnan(v)))}

def levels_of(arm, det):
    return sorted({r["agreement"] for s in rows[(arm, det)] for r in rows[(arm, det)][s]} | {1.0})

for det in DETS:
    ev = sorted(items[("lora7", det)]); n = len(ev); ix = {e: i for i, e in enumerate(ev)}
    idx = rng.choice(n, size=(B, n), replace=True)   # same draw as the earlier analysis
    w = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)
    w1 = np.ones((1, n))
    L = arrays("lora7", det, ev, levels_of("lora7", det))
    SC = {a: arrays("rk_" + a, det, ev, levels_of("rk_" + a, det)) for a in ARMS}
    FULL = {a: arrays("filt_k4" if a == "filt_k4" else "rk_" + a, det, ev, [0.0]) for a in ARMS}  # all claims
    out = {"n_events": n}
    def thinned(K, F, S, wt, tgt):
        y, mif, mis, maf, mas = curve_w(K, F, S, wt)
        return {k: at_yield_vec(y, v, tgt) for k, v in zip(KEYS, (mif, mis, maf, mas))}
    def full(a, wt):
        y, mif, mis, maf, mas = curve_w(*FULL[a], wt)
        return y[:, 0], {k: v[:, 0] for k, v in zip(KEYS, (mif, mis, maf, mas))}
    comps = {}
    # target family 1: K=4 full yield (the earlier analysis's target); target family 2: each K=k (k=1..3) full yield; family 3: sign full yield
    for tgt_arm in ["filt_k4", "filt_k1", "filt_k2", "filt_k3", "filt_sign"]:
        for wt, tag in ((w1, "pt"), (w, "bt")):
            ty, tfull = full(tgt_arm, wt)
            lo = thinned(*L, wt, ty)
            comps.setdefault((tgt_arm, "lora7_thinned"), {})[tag] = (ty, lo)
            comps.setdefault((tgt_arm, tgt_arm + "_full"), {})[tag] = (ty, tfull)
            for a in ARMS:
                if a == tgt_arm:
                    continue
                comps.setdefault((tgt_arm, "rk_" + a + "_thinned"), {})[tag] = (ty, thinned(*SC[a], wt, ty))
    # check the LoRA side against the earlier analysis
    pt = comps[("filt_k4", "lora7_thinned")]["pt"][1]; bf = comps[("filt_k4", "filt_k4_full")]["pt"][1]
    for k in KEYS:
        d = pt[k][0] - bf[k][0]; ref = a1[det]["lora7_minus_k4_at_k4_yield"][k]
        assert abs(d - ref["mean"]) < 1e-9, (det, k, d, ref)
        bt = comps[("filt_k4", "lora7_thinned")]["bt"][1][k] - comps[("filt_k4", "filt_k4_full")]["bt"][1][k]
        assert abs(np.nanquantile(bt, .025) - ref["lo"]) < 1e-12 and abs(np.nanquantile(bt, .975) - ref["hi"]) < 1e-12, (det, k)
    out["analysis1_reproduced"] = True
    # per-target summary: every arm's precision at the target and LoRA minus arm
    for tgt_arm in ["filt_k4", "filt_k1", "filt_k2", "filt_k3", "filt_sign"]:
        T = out.setdefault("target=" + tgt_arm + "_full_yield", {})
        ty = comps[(tgt_arm, "lora7_thinned")]["pt"][0][0]
        T["target_yield"] = float(ty)
        lp, lb = comps[(tgt_arm, "lora7_thinned")]["pt"][1], comps[(tgt_arm, "lora7_thinned")]["bt"][1]
        T["lora7_thinned"] = {k: float(lp[k][0]) for k in KEYS}
        for name, c in comps.items():
            if name[0] != tgt_arm or name[1] == "lora7_thinned":
                continue
            ap_, ab_ = c["pt"][1], c["bt"][1]
            if np.isnan(ap_["micro_strict"][0]):
                T[name[1]] = "target not reachable (arm's full yield below target)"; continue
            T[name[1]] = {"precision": {k: float(ap_[k][0]) for k in KEYS},
                          "lora7_minus_arm": {k: ci(lb[k] - ab_[k], lp[k][0] - ap_[k][0]) for k in KEYS}}
    # (a) per-event matching: K=4 ranked keeps top-c_e claims, c_e = LoRA's per-event thinned count at the K=4 target
    KLa, FLa, SLa = L; lev = levels_of("lora7", det)
    y, *_ = curve_w(KLa, FLa, SLa, w1); y = y[0]; tgt = full("filt_k4", w1)[0][0]
    o = np.argsort(y); ys = y[o]
    j = np.searchsorted(ys, tgt); j1, j2 = o[max(j - 1, 0)], o[min(j, len(o) - 1)]
    wgt = 0.0 if ys[min(j, len(o) - 1)] == ys[max(j - 1, 0)] else (tgt - y[j1]) / (y[j2] - y[j1])
    ns = KLa.shape[1]
    cL = (1 - wgt) * KLa[:, :, j1].mean(1) + wgt * KLa[:, :, j2].mean(1)
    fL = (1 - wgt) * FLa[:, :, j1].mean(1) + wgt * FLa[:, :, j2].mean(1)
    sL = (1 - wgt) * SLa[:, :, j1].mean(1) + wgt * SLa[:, :, j2].mean(1)
    srt = defaultdict(list)
    for r in rows[("rk_filt_k4", det)][0]:
        srt[r["event_id"]].append(r)
    cS, fS, sS = np.zeros(n), np.zeros(n), np.zeros(n)
    for e, rs in srt.items():
        rs.sort(key=lambda r: -r["agreement"]); c = cL[ix[e]]; m = int(np.floor(c + 1e-12)); fr = c - m
        for i, r in enumerate(rs):
            q = 1.0 if i < m else (fr if i == m else 0.0)
            cS[ix[e]] += q; fS[ix[e]] += q * r["frozen_ok"]; sS[ix[e]] += q * r["strict_ok"]
    def micro(W, c, f):
        return (W @ f) / (W @ c)
    def macro(W, c, f):
        has = (c > 1e-12).astype(float); p = np.where(c > 1e-12, f / np.where(c > 0, c, 1), 0)
        return (W @ p) / (W @ has)
    A = {}
    for k, (fn, l_, s_) in {"micro_frozen": (micro, fL, fS), "micro_strict": (micro, sL, sS),
                            "macro_frozen": (macro, fL, fS), "macro_strict": (macro, sL, sS)}.items():
        ptv = fn(w1, cL, l_)[0] - fn(w1, cS, s_)[0]
        bt = fn(w, cL, l_) - fn(w, cS, s_)
        A[k] = {"lora7": float(fn(w1, cL, l_)[0]), "k4_per_event_matched": float(fn(w1, cS, s_)[0]), "lora7_minus_script": ci(bt, ptv)}
    A["claims_per_event"] = {"lora7": float(cL.mean()), "script": float(cS.mean()),
                             "events_where_script_has_fewer_than_lora": int(np.sum(cS < cL - 1e-9))}
    A["note"] = "per-event counts fixed at the point-estimate interpolation; bootstrap resamples events with those per-event sums"
    out["a_per_event_matched_K4"] = A
    for i, e in enumerate(ev):
        csvrows.append([det, e, cL[i], fL[i], sL[i], cS[i], fS[i], sS[i]])
    res[det] = out
import os
os.makedirs(OUTDIR, exist_ok=True)
json.dump(res, open(f"{OUTDIR}/matched_yield_control.json", "w"), indent=1)
with open(f"{OUTDIR}/per_window_matched_yield_control.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["detector", "event_id", "lora7_kept", "lora7_fixed_ok", "lora7_strict_ok", "k4_ranked_kept", "k4_ranked_fixed_ok", "k4_ranked_strict_ok"])
    wr.writerows(csvrows)
fmt = lambda r: f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
for det, o in res.items():
    print("==", det, "n", o["n_events"], "the earlier analysis reproduced", o["analysis1_reproduced"])
    for tk, T in o.items():
        if not tk.startswith("target="):
            continue
        print(" ", tk, "Y=%.3f" % T["target_yield"], "lora7 thinned micro f/s %.3f/%.3f" % (T["lora7_thinned"]["micro_frozen"], T["lora7_thinned"]["micro_strict"]))
        for a, v in T.items():
            if a in ("target_yield", "lora7_thinned"):
                continue
            if isinstance(v, str):
                print("    ", a, v); continue
            print("    ", a, "micro f/s %.3f/%.3f" % (v["precision"]["micro_frozen"], v["precision"]["micro_strict"]), "| L-arm fixed", fmt(v["lora7_minus_arm"]["micro_frozen"]), "strict", fmt(v["lora7_minus_arm"]["micro_strict"]), "macro strict", fmt(v["lora7_minus_arm"]["macro_strict"]))
    A = o["a_per_event_matched_K4"]
    print("  (a) per-event matched:", A["claims_per_event"], "fixed", fmt(A["micro_frozen"]["lora7_minus_script"]), "strict", fmt(A["micro_strict"]["lora7_minus_script"]), "macro strict", fmt(A["macro_strict"]["lora7_minus_script"]))
