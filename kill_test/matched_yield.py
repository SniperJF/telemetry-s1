"""Matched-yield comparison (STRICT_SCORER_SPEC.md section 5).
Inputs: strict_scorer outputs (per-claim rows with agreement, frozen_ok, strict_ok) for the baseline and LLM arms.
usage: python matched_yield.py --baseline strict_base.json --llm strict_llm1.json [strict_llm2.json ...] --out out.json
"""
import argparse, json
from collections import defaultdict
import numpy as np

LEVELS_8 = [k / 8 for k in range(1, 9)]


def curves(claim_rows_by_seed, events_by_seed):
    """Return list of operating points (t, yield, micro frozen, micro strict, macro frozen, macro strict)."""
    seeds = sorted(claim_rows_by_seed)
    levels = sorted({r["agreement"] for s in seeds for r in claim_rows_by_seed[s]} | {1.0})
    pts = []
    for t in levels:
        ys, kf, ks, mf, ms = [], [], [], [], []
        for s in seeds:
            evs = events_by_seed[s]
            kept = defaultdict(list)
            for r in claim_rows_by_seed[s]:
                if r["agreement"] >= t - 1e-12:
                    kept[r["event_id"]].append(r)
            n_ev = len(evs)
            nk = sum(len(v) for v in kept.values())
            ys.append(nk / n_ev if n_ev else 0.0)
            kf.append(sum(r["frozen_ok"] for v in kept.values() for r in v))
            ks.append(sum(r["strict_ok"] for v in kept.values() for r in v))
            resp = [v for v in kept.values() if v]
            mf.append(float(np.mean([np.mean([r["frozen_ok"] for r in v]) for v in resp])) if resp else None)
            ms.append(float(np.mean([np.mean([r["strict_ok"] for r in v]) for v in resp])) if resp else None)
        nk_tot = sum(len([r for r in claim_rows_by_seed[s] if r["agreement"] >= t - 1e-12]) for s in seeds)
        pts.append({"t": t, "yield": float(np.mean(ys)),
                    "micro_frozen": (sum(kf) / nk_tot) if nk_tot else None,
                    "micro_strict": (sum(ks) / nk_tot) if nk_tot else None,
                    "kept": nk_tot,
                    "macro_frozen": float(np.mean([x for x in mf if x is not None])) if any(x is not None for x in mf) else None,
                    "macro_strict": float(np.mean([x for x in ms if x is not None])) if any(x is not None for x in ms) else None})
    return sorted(pts, key=lambda p: p["yield"])


def at_yield(pts, target, key):
    pts = [p for p in pts if p[key] is not None]
    if not pts or target > pts[-1]["yield"] + 1e-12:
        return None
    if target <= pts[0]["yield"]:
        return pts[0][key]
    for p1, p2 in zip(pts, pts[1:]):
        if p1["yield"] <= target <= p2["yield"]:
            if p2["yield"] == p1["yield"]:
                return p2[key]
            w = (target - p1["yield"]) / (p2["yield"] - p1["yield"])
            # interpolate counts: kept = yield * N proportional; use yield as kept proxy
            c1, c2 = p1[key] * p1["yield"], p2[key] * p2["yield"]
            kk = p1["yield"] + w * (p2["yield"] - p1["yield"])
            return (c1 + w * (c2 - c1)) / kk if kk > 0 else None
    return pts[-1][key]


def load(path):
    d = json.loads(open(path).read())
    rows = defaultdict(lambda: defaultdict(list))
    evs = defaultdict(lambda: defaultdict(set))
    for g, cl in d["claims"].items():
        base, s = g.rsplit("|seed", 1)
        rows[base][int(s)].extend(cl)
        evs[base][int(s)] |= set(d["groups"][g]["per_event"])
    return rows, evs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--llm", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    brows, bevs = load(a.baseline)
    res = {}
    arms = [("baseline", a.baseline)] + [("llm", p) for p in a.llm]
    allc = {}
    for kind, p in arms:
        r, e = load(p)
        for base in r:
            allc[(kind, base)] = curves(r[base], e[base])
    for (kind, base), pts in allc.items():
        if kind != "baseline":
            continue
        det = base.split("|")[1]
        target = pts[-1]["yield"]
        res.setdefault(det, {})["baseline"] = {"yield": target, "curve": pts,
                                               "micro_frozen": pts[-1]["micro_frozen"], "micro_strict": pts[-1]["micro_strict"],
                                               "macro_frozen": pts[-1]["macro_frozen"], "macro_strict": pts[-1]["macro_strict"]}
    for (kind, base), pts in allc.items():
        if kind == "baseline":
            continue
        det = base.split("|")[1]
        if det not in res:
            continue
        target = res[det]["baseline"]["yield"]
        res[det][base] = {"yield_full": pts[-1]["yield"], "curve": pts,
                          "full_micro_frozen": pts[-1]["micro_frozen"], "full_micro_strict": pts[-1]["micro_strict"],
                          "at_baseline_yield": {k: at_yield(pts, target, k) for k in
                                                ("micro_frozen", "micro_strict", "macro_frozen", "macro_strict")}}
    json.dump(res, open(a.out, "w"), indent=1)
    for det, dd in sorted(res.items()):
        b = dd["baseline"]
        print(f"[{det}] baseline yield {b['yield']:.3f} micro frozen {b['micro_frozen']:.3f} strict {b['micro_strict']:.3f}")
        for k, v in sorted(dd.items()):
            if k == "baseline":
                continue
            f = lambda x: "NA" if x is None else f"{x:.3f}"
            ay = v["at_baseline_yield"]
            print(f"   {k}: yield {v['yield_full']:.3f} full micro frozen {f(v['full_micro_frozen'])} strict {f(v['full_micro_strict'])}"
                  f" | at baseline yield: micro frozen {f(ay['micro_frozen'])} strict {f(ay['micro_strict'])} macro frozen {f(ay['macro_frozen'])} strict {f(ay['macro_strict'])}")


if __name__ == "__main__":
    main()
