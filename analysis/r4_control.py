"""Round 4: matched-yield comparison of the 7B LoRA (agreement ranking) with scripts thinned by gold-free rankers fitted on
the development split (r4_rankers.py), post-thinning coverage, precision-vs-yield curves and a stratified bootstrap.
Reuses the earlier matched-yield analysis script analysis1_matched_yield.py loading code and helpers (arrays, curve_w, at_yield_vec, which wrap
kill_test/matched_yield.py @ 8b2f388) with its input directory pointed at the check-(c)-fixed results (identical LoRA side).
Conventions as before: paired by event, numpy default_rng(0), B = 2000 (the same draw as the earlier analysis per detector), 95% percentile CI.
Coverage = the paper's single definition: per run (seed), share of scored events with >= 1 kept eligible clustered claim,
averaged over seeds, interpolated in yield exactly like precision. Per-event matching: script coverage = mean over events of
min(kept, 1) (fractional at the interpolated last claim).
usage: python r4_control.py ANALYSIS1_SCRIPT RESULTS_DIR R3_CLAIMS_DIR R4_RANKER_DIR OUT_DIR"""
import csv, json, sys, os
from collections import defaultdict
import numpy as np
A1, RES, R3, R4, OUTDIR = sys.argv[1:6]
src = open(A1).read().split("\nres = {}\n")[0]
src = "\n".join(('R = "%s/"' % RES) if l.startswith("R = ") else l for l in src.split("\n"))
sys.argv = [A1, "/dev/null"]; G = {"__name__": "a1"}; exec(compile(src, A1, "exec"), G)
rows, items, arrays, curve_w, at_yield_vec = G["rows"], G["items"], G["arrays"], G["curve_w"], G["at_yield_vec"]
DETS = G["DETS"]; B = 2000
BASES = ["filt_k4", "filt_sign", "plain"]; RANKERS = ["absz", "lr", "gbm", "sign", "heur"]
for a in ["filt_k1", "filt_k2", "filt_k3", "filt_k4", "filt_sign", "plain"]:
    for l in open(f"{R3}/claims_{a}.jsonl"):
        d = json.loads(l); rows[("rk_" + a, d["detector"])][0].append(d)
for rk in RANKERS:
    for b in BASES:
        for l in open(f"{R4}/claims_{rk}_{b}.jsonl"):
            d = json.loads(l); rows[(f"{rk}_{b}", d["detector"])][0].append(d)
KEYS = ["micro_frozen", "micro_strict", "macro_frozen", "macro_strict"]
def ci(v, pt):
    v = np.asarray(v, float)
    return {"mean": float(pt), "lo": float(np.nanquantile(v, .025)), "hi": float(np.nanquantile(v, .975)), "n_boot_defined": int(np.sum(~np.isnan(v)))}
def levels_of(arm, det):
    return sorted({r["agreement"] for s in rows[(arm, det)] for r in rows[(arm, det)][s]} | {1.0})
def strata_of(e):
    p = e.split(":")[0]; return p if p.startswith("mission") else "synthetic"
res = {}; curves_csv = []; cov_rows = []
rng = np.random.default_rng(0); rng_s = np.random.default_rng(0)
for det in DETS:
    ev = sorted(items[("lora7", det)]); n = len(ev); ix = {e: i for i, e in enumerate(ev)}
    idx = rng.choice(n, size=(B, n), replace=True)
    w = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float); w1 = np.ones((1, n))
    # stratified draw: resample events within mission1 / mission2 / synthetic, stratum sizes fixed
    st = np.array([strata_of(e) for e in ev]); ws = np.zeros((B, n))
    for s_ in sorted(set(st)):
        mem = np.where(st == s_)[0]
        pick = rng_s.choice(mem, size=(B, len(mem)), replace=True)
        for b in range(B): ws[b] += np.bincount(pick[b], minlength=n)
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
    out = {"n_events": n, "strata": {s_: int(np.sum(st == s_)) for s_ in sorted(set(st))}}
    # target: K=4 full yield (headline)
    ty1, k4full1 = at("filt_k4", w1, None, full=True); tyb, k4fullb = at("filt_k4", w, None, full=True)
    L1 = at("lora7", w1, ty1); Lb = at("lora7", w, tyb)
    ref = G.get("res")
    out["target_yield"] = float(ty1[0])
    out["lora7_thinned"] = {k: float(v[0]) for k, v in L1.items()}
    out["k4_full"] = {k: float(v[0]) for k, v in k4full1.items()}
    out["headline_lora7_minus_k4_full"] = {k: ci(Lb[k] - k4fullb[k], L1[k][0] - k4full1[k][0]) for k in KEYS}
    # LoRA per-event counts at the K4 target (as in matched_yield_control.py (a))
    KLa, FLa, SLa = arr("lora7"); y = curve_w(KLa, FLa, SLa, w1)[0][0]; tgt = ty1[0]
    o = np.argsort(y); ys = y[o]; j = np.searchsorted(ys, tgt); j1, j2 = o[max(j - 1, 0)], o[min(j, len(o) - 1)]
    wgt = 0.0 if ys[min(j, len(o) - 1)] == ys[max(j - 1, 0)] else (tgt - y[j1]) / (y[j2] - y[j1])
    cL = (1 - wgt) * KLa[:, :, j1].mean(1) + wgt * KLa[:, :, j2].mean(1)
    fL = (1 - wgt) * FLa[:, :, j1].mean(1) + wgt * FLa[:, :, j2].mean(1)
    sL = (1 - wgt) * SLa[:, :, j1].mean(1) + wgt * SLa[:, :, j2].mean(1)
    def micro(W, c, f): return (W @ f) / (W @ c)
    def macro(W, c, f):
        has = (c > 1e-12).astype(float); p = np.where(c > 1e-12, f / np.where(c > 0, c, 1), 0); return (W @ p) / (W @ has)
    def per_event(arm):
        srt = defaultdict(list)
        for r in rows[(arm, det)][0]: srt[r["event_id"]].append(r)
        cS, fS, sS = np.zeros(n), np.zeros(n), np.zeros(n)
        for e, rs in srt.items():
            if e not in ix: continue
            rs.sort(key=lambda r: (-r.get("raw_score", r["agreement"]), -(r.get("absz") or 0.0)))
            c = cL[ix[e]]; m = int(np.floor(c + 1e-12)); fr = c - m
            for i, r in enumerate(rs):
                q = 1.0 if i < m else (fr if i == m else 0.0)
                cS[ix[e]] += q; fS[ix[e]] += q * r["frozen_ok"]; sS[ix[e]] += q * r["strict_ok"]
        return cS, fS, sS
    def pe_metrics(c, f, s, W):
        return {"micro_frozen": micro(W, c, f), "micro_strict": micro(W, c, s), "macro_frozen": macro(W, c, f), "macro_strict": macro(W, c, s),
                "coverage": (W @ np.minimum(c, 1.0)) / W.sum(1)}
    Lpe1, Lpeb, Lpes = pe_metrics(cL, fL, sL, w1), pe_metrics(cL, fL, sL, w), pe_metrics(cL, fL, sL, ws)
    out["lora7_per_event_counts"] = {"claims_per_event": float(cL.mean()), "coverage_min1": float(Lpe1["coverage"][0])}
    arms = {}
    for rk in RANKERS:
        for b in BASES:
            arm = f"{rk}_{b}"; cS, fS, sS = per_event(arm)
            S1, Sb, Ss = pe_metrics(cS, fS, sS, w1), pe_metrics(cS, fS, sS, w), pe_metrics(cS, fS, sS, ws)
            A = {"per_event": {"claims_per_event": float(cS.mean()), "events_fewer_than_lora": int(np.sum(cS < cL - 1e-9)),
                               "precision": {k: float(S1[k][0]) for k in KEYS}, "coverage": float(S1["coverage"][0]),
                               "lora7_minus_arm": {k: ci(Lpeb[k] - Sb[k], Lpe1[k][0] - S1[k][0]) for k in KEYS},
                               "lora7_minus_arm_stratified": {k: ci(Lpes[k] - Ss[k], Lpe1[k][0] - S1[k][0]) for k in ("micro_frozen", "micro_strict")}}}
            full_y = float(arr(arm, True)[0].sum(axis=(1,)).mean()) if False else float(curve_w(*arr(arm, True), w1)[0][0, 0])
            A["full_yield"] = full_y
            if full_y + 1e-9 >= ty1[0]:
                g1 = at(arm, w1, ty1); gb = at(arm, w, tyb)
                A["global"] = {"precision": {k: float(g1[k][0]) for k in KEYS}, "coverage": float(g1["coverage"][0]),
                               "lora7_minus_arm": {k: ci(Lb[k] - gb[k], L1[k][0] - g1[k][0]) for k in KEYS}}
            else:
                A["global"] = "target not reachable"
            arms[arm] = A
            print(det, arm, "pe cpe %.2f strict %.3f d %+.3f [%+.3f,%+.3f] cov %.3f" % (A["per_event"]["claims_per_event"], A["per_event"]["precision"]["micro_strict"],
                  *[A["per_event"]["lora7_minus_arm"]["micro_strict"][x] for x in ("mean", "lo", "hi")], A["per_event"]["coverage"]), flush=True)
    out["arms"] = arms
    # stratified bootstrap of the headline (LoRA thinned vs K4 full at K4 yield) + per-stratum point estimates
    tys, k4s = at("filt_k4", ws, None, full=True); Ls = at("lora7", ws, tys)
    out["headline_stratified"] = {k: ci(Ls[k] - k4s[k], L1[k][0] - k4full1[k][0]) for k in KEYS}
    per_st = {}
    for s_ in sorted(set(st)):
        wm = (st == s_).astype(float)[None, :]
        tyx, kx = at("filt_k4", wm, None, full=True); Lx = at("lora7", wm, tyx)
        per_st[s_] = {"n": int(wm.sum()), "target_yield": float(tyx[0]), **{k: float(Lx[k][0] - kx[k][0]) for k in ("micro_frozen", "micro_strict")}}
    out["headline_per_stratum_point"] = per_st
    # coverage at every round-3 matched yield (point estimates): LoRA thinned and each script arm (full or |peak z|-thinned)
    covs = {}
    for tarm in ["filt_k4", "filt_k1", "filt_k2", "filt_k3", "filt_sign"]:
        tyx, tf = at("rk_" + tarm, w1, None, full=True); lx = at("lora7", w1, tyx)
        C = {"target_yield": float(tyx[0]), "lora7_thinned": float(lx["coverage"][0]), tarm + "_full": float(tf["coverage"][0])}
        for a in ["filt_k1", "filt_k2", "filt_k3", "filt_k4", "filt_sign", "plain"]:
            if a == tarm: continue
            ax = at("rk_" + a, w1, tyx); C["rk_" + a + "_thinned"] = None if np.isnan(ax["coverage"][0]) else float(ax["coverage"][0])
        covs["target=" + tarm] = C
    out["coverage_round3_targets"] = covs
    # precision-vs-yield curves: LoRA (agreement) vs each script ranker (global thinning); CI for LoRA minus the dev-best ranker (gbm)
    full_y = {a: arms[a]["full_yield"] for a in arms}
    grid = sorted(set([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, round(float(ty1[0]), 3)]))
    cur = {}
    for Y in grid:
        t1 = np.full(1, Y); tb = np.full(B, Y)
        l1 = at("lora7", w1, t1); row = {"yield": Y, "lora7": {k: float(l1[k][0]) for k in ("micro_frozen", "micro_strict", "coverage")}}
        lb = None
        for a in arms:
            if full_y[a] + 1e-9 < Y: continue
            a1 = at(a, w1, t1); row[a] = {k: float(a1[k][0]) for k in ("micro_frozen", "micro_strict", "coverage")}
            if a.startswith("gbm_"):
                if lb is None: lb = at("lora7", w, tb)
                ab = at(a, w, tb)
                row[a]["lora7_minus"] = {k: ci(lb[k] - ab[k], l1[k][0] - a1[k][0]) for k in ("micro_frozen", "micro_strict")}
        cur[str(Y)] = row
        for a, v in row.items():
            if a == "yield": continue
            curves_csv.append([det, Y, a, v["micro_frozen"], v["micro_strict"], v["coverage"]])
    out["curves"] = cur
    res[det] = out
os.makedirs(OUTDIR, exist_ok=True)
json.dump(res, open(f"{OUTDIR}/r4_control.json", "w"), indent=1)
with open(f"{OUTDIR}/r4_precision_vs_yield.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["detector", "yield", "arm", "micro_fixed", "micro_strict", "coverage"]); wr.writerows(curves_csv)
print("done")
