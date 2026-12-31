"""CPU analysis 1: matched-yield comparison of the fine-tuned 7B model (7B + LoRA v2, table_cite+abstain) with the
K=4 filtered script, rebuilt test split. Uses the paper's matched-yield code unchanged (kill_test/matched_yield.py @ 8b2f388:
claims ranked by agreement across the 8 samples, whole agreement levels, interpolation between adjacent levels) and adds a
paired event bootstrap (numpy default_rng(0), B = 2000, events resampled with replacement, the same resample for both arms).
Inputs (committed, branch filtered-script @ 26db37c): filtered_script/results/per_claim_scores.jsonl.gz, per_window_precision.csv.
"""
import csv, gzip, json, os, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.environ.get("TS1_KILL_TEST", str(Path.cwd() / "kill_test")))
import matched_yield as my

R = os.environ.get("TS1_RESULTS", str(Path.cwd() / "data" / "per_claim")) + "/"
OUT = sys.argv[1]
DETS = ["oracle", "robust_z", "lstm_telemanom"]
rows = defaultdict(lambda: defaultdict(list))   # (arm, det) -> seed -> rows
for l in gzip.open(R + "per_claim_scores.jsonl.gz", "rt"):
    d = json.loads(l)
    rows[(d["arm"], d["detector"])][int(d["seed"][4:])].append(d)
items = defaultdict(set)
for r in csv.DictReader(open(R + "per_window_precision.csv")):
    items[(r["arm"], r["detector"])].add(r["event_id"])

def evs(arm, det, seeds):
    return {s: items[(arm, det)] for s in seeds}

def arrays(arm, det, ev, levels):
    """per event x seed x level: kept claims, frozen ok, strict ok (claims with agreement >= level)."""
    seeds = sorted(rows[(arm, det)])
    ix = {e: i for i, e in enumerate(ev)}
    K = np.zeros((len(ev), len(seeds), len(levels))); F = K.copy(); S = K.copy()
    for si, s in enumerate(seeds):
        for r in rows[(arm, det)][s]:
            for li, t in enumerate(levels):
                if r["agreement"] >= t - 1e-12:
                    K[ix[r["event_id"]], si, li] += 1; F[ix[r["event_id"]], si, li] += r["frozen_ok"]; S[ix[r["event_id"]], si, li] += r["strict_ok"]
    return K, F, S

def curve_w(K, F, S, w):
    """weighted version of matched_yield.curves; w: (B, n_ev) event multiplicities. returns yield, micro f/s, macro f/s (B, L)."""
    n = w.sum(1)[:, None]
    ns = K.shape[1]
    y = sum(w @ K[:, s, :] for s in range(ns)) / ns / n
    kt = sum(w @ K[:, s, :] for s in range(ns))
    mif = sum(w @ F[:, s, :] for s in range(ns)) / np.where(kt > 0, kt, np.nan)
    mis = sum(w @ S[:, s, :] for s in range(ns)) / np.where(kt > 0, kt, np.nan)
    mf, ms = [], []
    for s in range(ns):
        resp = (K[:, s, :] > 0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            pf = np.where(resp > 0, F[:, s, :] / np.where(K[:, s, :] > 0, K[:, s, :], 1), 0)
            ps = np.where(resp > 0, S[:, s, :] / np.where(K[:, s, :] > 0, K[:, s, :], 1), 0)
        den = w @ resp
        mf.append((w @ pf) / np.where(den > 0, den, np.nan)); ms.append((w @ ps) / np.where(den > 0, den, np.nan))
    return y, mif, mis, np.nanmean(mf, 0), np.nanmean(ms, 0)

def at_yield_vec(y, v, target):
    """matched_yield.at_yield for each bootstrap row (curves sorted by yield ascending)."""
    out = np.full(y.shape[0], np.nan)
    for b in range(y.shape[0]):
        o = np.argsort(y[b]); pts = [{"yield": y[b, i], "k": v[b, i]} for i in o if not np.isnan(v[b, i])]
        r = my.at_yield(pts, target[b], "k")
        out[b] = np.nan if r is None else r
    return out

res = {}
rng = np.random.default_rng(0)
B = 2000
for det in DETS:
    ev = sorted(items[("lora7", det)])
    assert ev == sorted(items[("filt_k4", det)]) == sorted(items[("plain", det)])
    lseeds = sorted(rows[("lora7", det)])
    lpts = my.curves(rows[("lora7", det)], evs("lora7", det, lseeds))
    out = {"n_events": len(ev), "lora7_full_yield": lpts[-1]["yield"]}
    for base in ("plain", "filt_k4"):
        bpts = my.curves(rows[(base, det)], evs(base, det, sorted(rows[(base, det)])))
        tgt = bpts[-1]["yield"]
        pe = {k: my.at_yield(lpts, tgt, k) for k in ("micro_frozen", "micro_strict", "macro_frozen", "macro_strict")}
        out[base] = {"target_yield": tgt, "base": {k: bpts[-1][k] for k in ("micro_frozen", "micro_strict", "macro_frozen", "macro_strict")},
                     "lora7_at_target": pe}
    # bootstrap (paired by event), vs K=4
    levels = sorted({r["agreement"] for s in lseeds for r in rows[("lora7", det)][s]} | {1.0})
    KL, FL, SL = arrays("lora7", det, ev, levels)
    KB, FB, SB = arrays("filt_k4", det, ev, [1.0])
    idx = rng.choice(len(ev), size=(B, len(ev)), replace=True)
    w = np.stack([np.bincount(i, minlength=len(ev)) for i in idx]).astype(float)
    w1 = np.ones((1, len(ev)))
    for wt, tag in ((w1, "point"), (w, "boot")):
        yl, mif, mis, maf, mas = curve_w(KL, FL, SL, wt)
        yb, bif, bis, baf, bas = curve_w(KB, FB, SB, wt)
        tgt = yb[:, 0]
        d = {"micro_frozen": at_yield_vec(yl, mif, tgt) - bif[:, 0], "micro_strict": at_yield_vec(yl, mis, tgt) - bis[:, 0],
             "macro_frozen": at_yield_vec(yl, maf, tgt) - baf[:, 0], "macro_strict": at_yield_vec(yl, mas, tgt) - bas[:, 0]}
        if tag == "point":
            pt = {k: float(v[0]) for k, v in d.items()}
            # consistency check with the unchanged matched_yield code
            for k in pt:
                ref = out["filt_k4"]["lora7_at_target"][k] - out["filt_k4"]["base"][k]
                assert abs(ref - pt[k]) < 1e-9, (det, k, ref, pt[k])
        else:
            out["lora7_minus_k4_at_k4_yield"] = {k: {"mean": pt[k], "lo": float(np.nanquantile(v, 0.025)), "hi": float(np.nanquantile(v, 0.975)),
                                                     "n": len(ev), "n_boot_defined": int(np.sum(~np.isnan(v)))} for k, v in d.items()}
    res[det] = out
json.dump(res, open(OUT, "w"), indent=1)
f = lambda x: "NA" if x is None else f"{x:.3f}"
for det, o in res.items():
    print(f"[{det}] n={o['n_events']} lora7 full yield {o['lora7_full_yield']:.3f}")
    for base in ("plain", "filt_k4"):
        b = o[base]; p = b["lora7_at_target"]
        print(f"  vs {base}: target yield {b['target_yield']:.3f} | base micro f/s {f(b['base']['micro_frozen'])}/{f(b['base']['micro_strict'])}"
              f" | lora7 at target micro f/s {f(p['micro_frozen'])}/{f(p['micro_strict'])} macro f/s {f(p['macro_frozen'])}/{f(p['macro_strict'])}")
    for k, v in o["lora7_minus_k4_at_k4_yield"].items():
        print(f"  lora7 - K4 at K4 yield, {k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] n={v['n']} (boot defined {v['n_boot_defined']})")
