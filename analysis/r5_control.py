"""Round 5: symmetric matched-yield comparison. The 7B LoRA is ranked by agreement (the paper), or by its own dev-fitted LR / GBM
ranker (r5_rankers.py); the scripts (plain, K=4, sign-rule) by their dev-fitted LR / GBM rankers or the best dev heuristic
(r4_rankers.py). For every pairing: (i) per-event matching (script thinned in each event to the LoRA's per-event kept count when
the LoRA, ranked by that ranker, is thinned to K=4's full yield) and (ii) global thinning of both sides to K=4's full yield
(target re-estimated in every replicate, as in the headline). Paired event bootstrap, numpy default_rng(0), B = 2000 (the same
draw as A1/round 4 per detector), 95% percentile CI; strict and fixed, micro and macro. Coverage = paper definition.
Also: coverage gaps at 1.0 and 2.0 claims/event and at the matched yield; precision/coverage-vs-yield points for the figure.
usage: python r5_control.py ANALYSIS1_SCRIPT RESULTS_DIR R4_RANKER_DIR R5_RANKER_DIR OUT_DIR"""
import csv, json, sys, os
from collections import defaultdict
import numpy as np
A1, RES, R4, R5, OUTDIR = sys.argv[1:6]
src = open(A1).read().split("\nres = {}\n")[0]
src = "\n".join(('R = "%s/"' % RES) if l.startswith("R = ") else l for l in src.split("\n"))
sys.argv = [A1, "/dev/null"]; G = {"__name__": "a1"}; exec(compile(src, A1, "exec"), G)
rows, items, arrays, curve_w, at_yield_vec = G["rows"], G["items"], G["arrays"], G["curve_w"], G["at_yield_vec"]
DETS = G["DETS"]; B = 2000
BASES = ["plain", "filt_k4", "filt_sign"]; SRK = ["lr", "gbm", "heur"]
SCRIPTS = [f"{rk}_{b}" for b in BASES for rk in SRK]
LORA = {"agreement": "lora7", "lr": "lora_lr", "gbm": "lora_gbm"}
for a in SCRIPTS:
    for l in open(f"{R4}/claims_{a}.jsonl"):
        d = json.loads(l); rows[(a, d["detector"])][0].append(d)
for nm in ("lr", "gbm"):
    for l in open(f"{R5}/claims_lora_{nm}.jsonl"):
        d = json.loads(l); rows[(f"lora_{nm}", d["detector"])][int(d["seed"][4:])].append(d)
KEYS = ["micro_frozen", "micro_strict", "macro_frozen", "macro_strict"]
def ci(v, pt):
    v = np.asarray(v, float)
    return {"mean": float(pt), "lo": float(np.nanquantile(v, .025)), "hi": float(np.nanquantile(v, .975))}
def levels_of(arm, det):
    return sorted({r["agreement"] for s in rows[(arm, det)] for r in rows[(arm, det)][s]} | {1.0})
res = {}; curves_csv = []
rng = np.random.default_rng(0)
GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0]
for det in DETS:
    ev = sorted(items[("lora7", det)]); n = len(ev); ix = {e: i for i, e in enumerate(ev)}
    idx = rng.choice(n, size=(B, n), replace=True)
    w = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float); w1 = np.ones((1, n))
    for L in LORA.values():  # every LoRA arm must hold the same events and seeds
        assert {r["event_id"] for s in rows[(L, det)] for r in rows[(L, det)][s]} <= set(ev)
    cache = {}
    def arr(arm, full=False):
        k = (arm, full)
        if k not in cache: cache[k] = arrays(arm, det, ev, [0.0] if full else levels_of(arm, det))
        return cache[k]
    def cov_w(K, wt):
        ns = K.shape[1]
        return sum((wt @ (K[:, s, :] > 0).astype(float)) / wt.sum(1)[:, None] for s in range(ns)) / ns
    def at(arm, wt, tgt, full=False):
        K, F, S = arr(arm, full); y, mif, mis, maf, mas = curve_w(K, F, S, wt); cv = cov_w(K, wt)
        if full:
            return y[:, 0], dict(zip(KEYS + ["coverage"], [mif[:, 0], mis[:, 0], maf[:, 0], mas[:, 0], cv[:, 0]]))
        return {k: at_yield_vec(y, v, tgt) for k, v in zip(KEYS + ["coverage"], (mif, mis, maf, mas, cv))}
    def full_yield(arm): return float(curve_w(*arr(arm, True), w1)[0][0, 0])
    ty1, k4f1 = at("filt_k4", w1, None, full=True); tyb, k4fb = at("filt_k4", w, None, full=True)
    out = {"n_events": n, "target_yield": float(ty1[0]), "lora": {}, "scripts": {}, "pairs": {}, "coverage_gaps": {}, "curves": {}}
    def micro(W, c, f): return (W @ f) / (W @ c)
    def macro(W, c, f):
        has = (c > 1e-12).astype(float); p = np.where(c > 1e-12, f / np.where(c > 0, c, 1), 0); return (W @ p) / (W @ has)
    def pe_metrics(c, f, s, W):
        return {"micro_frozen": micro(W, c, f), "micro_strict": micro(W, c, s), "macro_frozen": macro(W, c, f), "macro_strict": macro(W, c, s),
                "coverage": (W @ np.minimum(c, 1.0)) / W.sum(1)}
    def per_event_counts(L, tgt):
        K, F, S = arr(L); y = curve_w(K, F, S, w1)[0][0]
        o = np.argsort(y); ys = y[o]; j = np.searchsorted(ys, tgt); j1, j2 = o[max(j - 1, 0)], o[min(j, len(o) - 1)]
        wgt = 0.0 if ys[min(j, len(o) - 1)] == ys[max(j - 1, 0)] else (tgt - y[j1]) / (y[j2] - y[j1])
        return tuple((1 - wgt) * X[:, :, j1].mean(1) + wgt * X[:, :, j2].mean(1) for X in (K, F, S))
    srt_cache = {}
    def per_event(arm, cL):
        if arm not in srt_cache:
            srt = defaultdict(list)
            for r in rows[(arm, det)][0]: srt[r["event_id"]].append(r)
            for e in srt: srt[e].sort(key=lambda r: (-r.get("raw_score", r["agreement"]), -(r.get("absz") or 0.0)))
            srt_cache[arm] = srt
        cS, fS, sS = np.zeros(n), np.zeros(n), np.zeros(n)
        for e, rs in srt_cache[arm].items():
            if e not in ix: continue
            c = cL[ix[e]]; m = int(np.floor(c + 1e-12)); fr = c - m
            for i, r in enumerate(rs):
                q = 1.0 if i < m else (fr if i == m else 0.0)
                cS[ix[e]] += q; fS[ix[e]] += q * r["frozen_ok"]; sS[ix[e]] += q * r["strict_ok"]
        return cS, fS, sS
    # script global thinning at the K=4 target (independent of the LoRA ranker)
    SG = {}
    for a in SCRIPTS:
        fy = full_yield(a); out["scripts"][a] = {"full_yield": fy}
        if fy + 1e-9 >= ty1[0]:
            SG[a] = (at(a, w1, ty1), at(a, w, tyb))
            out["scripts"][a]["global"] = {k: float(SG[a][0][k][0]) for k in KEYS + ["coverage"]}
    for lname, L in LORA.items():
        L1, Lb = at(L, w1, ty1), at(L, w, tyb)
        cL, fL, sL = per_event_counts(L, ty1[0])
        Lpe1, Lpeb = pe_metrics(cL, fL, sL, w1), pe_metrics(cL, fL, sL, w)
        out["lora"][lname] = {"global": {k: float(L1[k][0]) for k in KEYS + ["coverage"]}, "per_event_claims": float(cL.mean()),
                              "per_event_coverage": float(Lpe1["coverage"][0]), "per_event_precision": {k: float(Lpe1[k][0]) for k in KEYS}}
        for a in SCRIPTS:
            cS, fS, sS = per_event(a, cL)
            S1, Sb = pe_metrics(cS, fS, sS, w1), pe_metrics(cS, fS, sS, w)
            P = {"per_event": {"script_claims": float(cS.mean()), "script_coverage": float(S1["coverage"][0]), "lora_coverage": float(Lpe1["coverage"][0]),
                               "script": {k: float(S1[k][0]) for k in KEYS}, "lora": {k: float(Lpe1[k][0]) for k in KEYS},
                               "delta": {k: ci(Lpeb[k] - Sb[k], Lpe1[k][0] - S1[k][0]) for k in KEYS}}}
            if a in SG:
                g1, gb = SG[a]
                P["global"] = {"script_coverage": float(g1["coverage"][0]), "lora_coverage": float(L1["coverage"][0]),
                               "script": {k: float(g1[k][0]) for k in KEYS}, "lora": {k: float(L1[k][0]) for k in KEYS},
                               "delta": {k: ci(Lb[k] - gb[k], L1[k][0] - g1[k][0]) for k in KEYS + ["coverage"]}}
            else:
                P["global"] = "target not reachable (script full yield %.2f)" % out["scripts"][a]["full_yield"]
            out["pairs"][f"{lname}|{a}"] = P
            dd = P["per_event"]["delta"]["micro_strict"]
            print(det, lname, a, "pe d %+.3f [%+.3f,%+.3f]" % (dd["mean"], dd["lo"], dd["hi"]), flush=True)
    # coverage gaps at fixed yields 1.0, 2.0 (global thinning; CI on the gap) and at the matched yield (above)
    FIGA = ["lora7", "lora_lr", "lora_gbm", "gbm_plain", "lr_plain", "heur_plain", "gbm_filt_k4", "gbm_filt_sign", "lr_filt_sign", "lr_filt_k4"]
    for Y in (1.0, 2.0, 3.0):
        t1 = np.full(1, Y); tb = np.full(B, Y); pts = {}
        for a in FIGA:
            if (full_yield(a) if not a.startswith("lora") else 9) + 1e-9 < Y: continue
            pts[a] = (at(a, w1, t1), at(a, w, tb))
        gaps = {}
        for L in ("lora7", "lora_lr", "lora_gbm"):
            for a in FIGA[3:]:
                if a in pts and L in pts:
                    gaps[f"{L}|{a}"] = {"lora_cov": float(pts[L][0]["coverage"][0]), "script_cov": float(pts[a][0]["coverage"][0]),
                                        "gap": ci(pts[L][1]["coverage"] - pts[a][1]["coverage"], pts[L][0]["coverage"][0] - pts[a][0]["coverage"][0]),
                                        "delta_strict": ci(pts[L][1]["micro_strict"] - pts[a][1]["micro_strict"], pts[L][0]["micro_strict"][0] - pts[a][0]["micro_strict"][0]),
                                        "delta_fixed": ci(pts[L][1]["micro_frozen"] - pts[a][1]["micro_frozen"], pts[L][0]["micro_frozen"][0] - pts[a][0]["micro_frozen"][0]),
                                        "lora_strict": float(pts[L][0]["micro_strict"][0]), "script_strict": float(pts[a][0]["micro_strict"][0])}
        out["coverage_gaps"][str(Y)] = gaps
    # curves for the figure (point estimates)
    for Y in sorted(set(GRID + [round(float(ty1[0]), 3)])):
        t1 = np.full(1, Y); row = {}
        for a in FIGA:
            if not a.startswith("lora") and full_yield(a) + 1e-9 < Y: continue
            v = at(a, w1, t1)
            row[a] = {k: float(v[k][0]) for k in ("micro_strict", "micro_frozen", "coverage")}
            curves_csv.append([det, Y, a, row[a]["micro_frozen"], row[a]["micro_strict"], row[a]["coverage"]])
        out["curves"][str(Y)] = row
    out["lowest_yield"] = {L: float(min(curve_w(*arr(L), w1)[0][0])) for L in ("lora7", "lora_lr", "lora_gbm")}
    res[det] = out
os.makedirs(OUTDIR, exist_ok=True)
json.dump(res, open(f"{OUTDIR}/r5_control.json", "w"), indent=1)
with open(f"{OUTDIR}/r5_precision_vs_yield.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["detector", "yield", "arm", "micro_fixed", "micro_strict", "coverage"]); wr.writerows(curves_csv)
print("done")
