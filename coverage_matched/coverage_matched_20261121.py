#!/usr/bin/env python3
"""POST-HOC coverage-matched claim-precision analysis (Telemetry S1 TEST), PREREG_DEVIATIONS item 18.

Plan: paper_pkg/supplement/coverage_matched_20261121/ANALYSIS_PLAN_COVERAGE.md (frozen 2026-11-22T00:41:09Z,
sha256 9892258937dbd52d8fe75c677959b07bb39820b39dcfac7921c0b4712488a903). CPU only, stored outputs only.
Imports the frozen scorer read-only from src/; writes only to the supplement folder above. Never edits src/ or runs/.
"""
from __future__ import annotations

import hashlib
import os
import json
import math
import pickle
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("TS1_ROOT", Path(__file__).resolve().parents[1] / "code"))
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import clustered_score as cs  # noqa: E402
from llm_claims import parse_claims  # noqa: E402

TEST = ROOT / "runs" / "20261118_204524_test"
OUT = ROOT / "paper_pkg" / "supplement" / "coverage_matched_20261121"
PLAN_SHA = "9892258937dbd52d8fe75c677959b07bb39820b39dcfac7921c0b4712488a903"
N_SAMPLES = 8
B = 2000
SEEDS = [0, 1, 2]
DETS = ["oracle", "robust_z", "lstm_telemanom"]
LORA_BASE = {"Qwen2.5-3B-Instruct-lora-sft-v2": "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct-lora-sft-v2": "Qwen2.5-7B-Instruct"}
PRIMARY_BASES = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]
AGREE_T = [k / N_SAMPLES for k in range(1, N_SAMPLES + 1)]
CONF_T = [round(0.05 * i, 2) for i in range(21)]
COV_GRID_FIXED = [0.10, 0.25, 0.50, 0.75, 0.90, 1.00]
YIELD_GRID_FIXED = [1.0, 2.0, 4.0]

G = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init():
    G["events"] = json.loads((TEST / "windows" / "events_used.json").read_text())
    G["windows"] = pickle.loads((TEST / "windows" / "windows.pkl").read_bytes())


def _close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and (math.isnan(a) or math.isnan(b)):
        return math.isnan(a) and math.isnan(b)
    return abs(float(a) - float(b)) <= tol


def work(job):
    sub, model, seed = job
    run = TEST / sub
    windows, events = G["windows"], G["events"]
    prompts = [p for p in json.loads((run / "prompts_index.json").read_text()) if p["perturb"] == "none"]
    for p in prompts:
        p["tol_s"] = float(windows[p["event_id"]]["tol_s"])
    by_pid = {}
    with (run / f"raw_{model}_seed{seed}.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["perturb"] == "none":
                by_pid[str(o["pid"])] = o["samples"]
    texts_n = [by_pid[str(p["pid"])] for p in prompts]
    recs, clustered = cs.score_samples(prompts, texts_n, events, windows, model, seed, N_SAMPLES)
    ev_by_g = defaultdict(set)
    for p in prompts:
        ev_by_g[cs.group_name(p, model, seed)].add(p["event_id"])
    summ = cs.summarise_clustered(clustered, {k: sorted(v) for k, v in ev_by_g.items()}, None, n_samples=N_SAMPLES)
    stored = json.loads((run / f"indep_sum_{model}_seed{seed}.json").read_text())
    # ---- reproduction gate
    chk = {"n_groups": 0, "n_event_cells": 0, "mismatch": [], "aurc_mismatch": []}
    for g, s in summ.items():
        st = stored.get(g)
        chk["n_groups"] += 1
        if st is None:
            chk["mismatch"].append({"group": g, "why": "group missing in stored"})
            chk["n_mismatch"] = chk.get("n_mismatch", 0) + 1
            continue
        if not _close(s["aurc"], st.get("aurc")):
            chk["aurc_mismatch"].append({"group": g, "new": s["aurc"], "stored": st.get("aurc")})
        spe, tpe = s["per_event"], st["per_event"]
        if set(spe) != set(tpe):
            chk["mismatch"].append({"group": g, "why": "event set differs"})
            chk["n_mismatch"] = chk.get("n_mismatch", 0) + 1
        for eid, d in spe.items():
            chk["n_event_cells"] += 1
            for m, v in d.items():
                if not _close(v, (tpe.get(eid) or {}).get(m)):
                    if len(chk["mismatch"]) < 50:
                        chk["mismatch"].append({"group": g, "event": eid, "metric": m, "new": v, "stored": (tpe.get(eid) or {}).get(m)})
                    chk.setdefault("n_mismatch", 0)
                    chk["n_mismatch"] = chk.get("n_mismatch", 0) + 1
    stored_groups = {g for g in stored if g.split("|")[2] == "none"}
    if set(summ) != stored_groups:
        chk["mismatch"].append({"why": "group sets differ", "new_only": sorted(set(summ) - stored_groups),
                                 "stored_only": sorted(stored_groups - set(summ))})
        chk["n_mismatch"] = chk.get("n_mismatch", 0) + 1
    chk.setdefault("n_mismatch", 0)
    # ---- per-claim rows (clustered representatives, exactly as summarise_clustered)
    rows = []
    for g, keys in clustered.items():
        cond, det, pert, mdl, sd = g.split("|")
        for k, items in keys.items():
            it = items[0]
            sc = it["score"]
            conf = it["claim"].get("confidence")
            try:
                conf = float(conf)
                if not np.isfinite(conf):
                    conf = 0.0
            except Exception:
                conf = 0.0
            rows.append((mdl, cond, det, seed, it["event_id"], float(it.get("agreement", 0.0)), conf,
                         bool(sc.get("eligible")), sc.get("fully_correct") is True, str(sc.get("type"))))
    # ---- per-sample pure abstention (all parsed claims abstain-type, or no claims)
    pure = defaultdict(lambda: [0, 0, 0])  # group -> [n samples, n pure-abstain-or-empty, n with abstain]
    for p, samples in zip(prompts, texts_n):
        g = cs.group_name(p, model, seed)
        for s in samples:
            cl = parse_claims(s) or []
            types = [(c.get("type") or "").strip().lower() for c in cl]
            pure[g][0] += 1
            pure[g][1] += int(all(t == "abstain" for t in types))
            pure[g][2] += int(any(t == "abstain" for t in types))
    evsets = {g: sorted(v) for g, v in ev_by_g.items()}
    return {"job": job, "check": chk, "rows": rows, "pure": dict(pure), "evsets": evsets}


# ------------------------------------------------------------------ curve machinery
def seg_value(D, M, T):
    """D, M: (B, K+1) ascending operating points incl. (0,0) in col 0. T: (B,) targets (counts). -> M(T)/T, NaN if T>D_max."""
    Bn, K1 = D.shape
    out = np.full(Bn, np.nan)
    dmax = D[:, -1]
    ok = (T <= dmax + 1e-9) & (T > 0)
    for b in np.where(ok)[0]:
        d, m, t = D[b], M[b], T[b]
        j = int(np.searchsorted(d, t - 1e-12, side="left"))
        j = max(1, min(j, K1 - 1))
        while j > 1 and d[j - 1] >= t:
            j -= 1
        dd = d[j] - d[j - 1]
        lam = 1.0 if dd <= 0 else (t - d[j - 1]) / dd
        out[b] = (m[j - 1] + lam * (m[j] - m[j - 1])) / t
    return out


def seg_integral(D, M, Tup):
    """Integral of precision(T) dT from 0 to Tup (counts), mixed-selector precision. NaN if Tup > D_max."""
    Bn, K1 = D.shape
    out = np.full(Bn, np.nan)
    for b in range(Bn):
        d, m, tu = D[b], M[b], Tup[b]
        if not np.isfinite(tu) or tu > d[-1] + 1e-9 or tu <= 0:
            continue
        tot = 0.0
        for j in range(1, K1):
            lo, hi = d[j - 1], min(d[j], tu)
            if hi <= lo:
                continue
            s = (m[j] - m[j - 1]) / (d[j] - d[j - 1])
            c0 = m[j - 1] - s * d[j - 1]
            tot += s * (hi - lo) + (c0 * math.log(hi / lo) if lo > 0 else 0.0)
        out[b] = tot
    return out


def build_arm(df_arm, ev_index, thresholds, score_col):
    """-> per-event matrices (E, K) of D (responding e-s), M (sum precision), Y (retained claims), C (correct retained),
    ordered by DEScending threshold (= ascending coverage)."""
    E, K = len(ev_index), len(thresholds)
    Dm, Mm, Ym, Cm = (np.zeros((E, K)) for _ in range(4))
    el = df_arm[df_arm["eligible"]]
    thr_desc = sorted(thresholds, reverse=True)
    for (eid, seed), g in el.groupby(["event_id", "seed"]):
        i = ev_index[eid]
        sc = g[score_col].to_numpy()
        ok = g["correct"].to_numpy()
        for k, t in enumerate(thr_desc):
            sel = sc >= t - 1e-9
            r = int(sel.sum())
            if r:
                c = int(ok[sel].sum())
                Dm[i, k] += 1
                Mm[i, k] += c / r
                Ym[i, k] += r
                Cm[i, k] += c
    return {"D": Dm, "M": Mm, "Y": Ym, "C": Cm, "thr": thr_desc}


def agg(mat, W):
    """W: (B+1, E) weights (row 0 = point estimate all ones). -> (B+1, K+1) with leading zero column."""
    x = W @ mat
    return np.concatenate([np.zeros((x.shape[0], 1)), x], axis=1)


def ci(v):
    v = np.asarray(v, float)
    pt = v[0]
    dr = v[1:]
    fin = dr[np.isfinite(dr)]
    if not np.isfinite(pt) or len(fin) == 0:
        return {"est": None if not np.isfinite(pt) else float(pt), "lo": None, "hi": None, "n_finite_draws": int(len(fin))}
    return {"est": float(pt), "lo": float(np.quantile(fin, 0.025)), "hi": float(np.quantile(fin, 0.975)),
            "n_finite_draws": int(len(fin))}


def fmt(c, sign=False):
    if c is None or c.get("est") is None:
        return "NA"
    f = "{:+.3f}" if sign else "{:.3f}"
    s = f.format(c["est"])
    if c.get("lo") is not None:
        s += " [" + f.format(c["lo"]) + ", " + f.format(c["hi"]) + "]"
    if c.get("n_finite_draws", B) < B:
        s += f" ({c['n_finite_draws']}/{B} draws defined)"
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = OUT / "ANALYSIS_PLAN_COVERAGE.md"
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == PLAN_SHA, "plan hash mismatch"
    jobs = []
    for sub in ("prompted", "lora"):
        for f in sorted((TEST / sub).glob("raw_*_seed*.jsonl")):
            m = re.match(r"raw_(.+)_seed(\d+)\.jsonl$", f.name)
            jobs.append((sub, m.group(1), int(m.group(2))))
    log("jobs", len(jobs))
    cache = OUT / ".scored_cache.pkl"
    if cache.exists():
        res = pickle.loads(cache.read_bytes())
        log("loaded scored cache", len(res))
    else:
        with Pool(8, initializer=_init) as pool:
            res = []
            for r in pool.imap_unordered(work, jobs):
                log("scored", r["job"], "groups", r["check"]["n_groups"], "mismatch", r["check"]["n_mismatch"],
                    "aurc_mismatch", len(r["check"]["aurc_mismatch"]))
                res.append(r)
        res.sort(key=lambda r: r["job"])
        cache.write_bytes(pickle.dumps(res))
    gate = {"jobs": [{"job": list(r["job"]), **r["check"]} for r in res]}
    gate["total_event_cells"] = sum(r["check"]["n_event_cells"] for r in res)
    gate["total_mismatch"] = sum(r["check"]["n_mismatch"] for r in res)
    gate["total_aurc_mismatch"] = sum(len(r["check"]["aurc_mismatch"]) for r in res)
    gate["pass"] = gate["total_mismatch"] == 0 and gate["total_aurc_mismatch"] == 0
    json.dump(gate, open(OUT / "reproduction_check.json", "w"), indent=1, default=str)
    log("REPRODUCTION GATE", "PASS" if gate["pass"] else "FAIL", gate["total_event_cells"], "cells",
        gate["total_mismatch"], "mismatches", gate["total_aurc_mismatch"], "aurc mismatches")
    if not gate["pass"]:
        (OUT / "RESULTS.md").write_text("# STOPPED: reproduction gate failed\n\nSee reproduction_check.json.\n")
        raise SystemExit("reproduction gate failed")

    analyse(res, OUT, None)
    for det in DETS:
        analyse(res, OUT / "sensitivity_prompted_events", det)
    log("ALL DONE")


def analyse(res, out, only_det):
    """only_det None: plan analysis (denominator = all 300 test events).
    only_det = d: SENSITIVITY (not in the frozen plan): denominator = events that received a table_cite prompt under
    detector d (events where d produced an evidence table); only arms of detector d plus free_text."""
    out.mkdir(parents=True, exist_ok=True)
    sfx = "" if only_det is None else f"_{only_det}"
    dets = DETS if only_det is None else [only_det]
    cols = ["model", "cond", "det", "seed", "event_id", "agreement", "self_conf", "eligible", "correct", "type"]
    df = pd.DataFrame([row for r in res for row in r["rows"]], columns=cols)
    if only_det is None:
        df.to_csv(out / "claims_clustered_rows.csv.gz", index=False)
    log("claim rows", len(df), "eligible", int(df["eligible"].sum()))

    events = json.loads((TEST / "windows" / "events_used.json").read_text())
    ev_ids = sorted(e["event_id"] for e in events)
    missing = {}
    for r in res:
        for g, evs in r["evsets"].items():
            missing[g] = sorted(set(ev_ids) - set(evs))
    if only_det is not None:
        keep = None
        for g, evs in ((g, evs) for r in res for g, evs in r["evsets"].items()):
            c, d = g.split("|")[0], g.split("|")[1]
            if c.startswith("table_cite") and d == only_det:
                keep = set(evs) if keep is None else (keep & set(evs))
        ev_ids = sorted(keep)
        df = df[df["event_id"].isin(keep)]
    else:
        json.dump({g: v for g, v in missing.items() if v}, open(out / "events_without_prompt_by_group.json", "w"), indent=1)
    log("analysis", only_det or "ALL-EVENTS", "events", len(ev_ids))
    ev_index = {e: i for i, e in enumerate(ev_ids)}
    E = len(ev_ids)
    N = E * len(SEEDS)
    # groups whose detector produced no evidence table for an event have no prompt for it: non-response (plan sec. 4)
    rng = np.random.default_rng(0)
    idx = rng.choice(E, size=(B, E), replace=True)
    W = np.zeros((B + 1, E))
    W[0] = 1.0
    for b in range(B):
        W[b + 1] = np.bincount(idx[b], minlength=E)

    # arms
    arms = {}
    present = df.groupby(["model", "cond", "det"]).size().index.tolist()
    for (model, cond, det) in present:
        if cond.startswith("free_text") and det != "oracle":
            continue
        if only_det is not None and not cond.startswith("free_text") and det != only_det:
            continue
        arms[(model, cond, det)] = df[(df["model"] == model) & (df["cond"] == cond) & (df["det"] == det)]
    log("arms", len(arms))
    # pure abstention descriptive
    pure = defaultdict(lambda: np.zeros(3))
    for r in res:
        for g, v in r["pure"].items():
            cond, det, pert, mdl, sd = g.split("|")
            pure[(mdl, cond, det)] += np.array(v)
    tv = json.loads((TEST / "test_verdict.json").read_text())
    tv_prec = {}
    for k, e in tv.get("metrics_table", {}).items():
        if e.get("perturb") == "none":
            p = ((e.get("claim_precision") or {}).get("pooled") or {}).get("mean")
            a = ((e.get("abstain_sample_frac") or {}).get("pooled") or {}).get("mean")
            tv_prec[(e["model"], e["cond"], e["det"])] = (p, a, e.get("aurc", {}).get("mean") if isinstance(e.get("aurc"), dict) else None)

    curves_rows, aurc_rows, desc_rows = [], [], []
    S = {}  # (arm, score) -> dict of aggregated matrices
    for score_name, score_col, thr in (("agreement", "agreement", AGREE_T), ("self_conf", "self_conf", CONF_T)):
        for arm, dfa in arms.items():
            m = build_arm(dfa, ev_index, thr, score_col)
            D, M, Y, C = agg(m["D"], W), agg(m["M"], W), agg(m["Y"], W), agg(m["C"], W)
            S[(arm, score_name)] = {"D": D, "M": M, "Y": Y, "C": C, "thr": m["thr"]}
            cov = D / N
            with np.errstate(invalid="ignore", divide="ignore"):
                prec = M / D
                mprec = C / Y
            for k, t in enumerate(m["thr"]):
                curves_rows.append({"model": arm[0], "cond": arm[1], "det": arm[2], "score": score_name, "threshold": t,
                                    "coverage": cov[0, k + 1], "coverage_lo": np.nanquantile(cov[1:, k + 1], .025),
                                    "coverage_hi": np.nanquantile(cov[1:, k + 1], .975),
                                    "precision_event_macro": prec[0, k + 1],
                                    "precision_lo": np.nanquantile(prec[1:, k + 1], .025) if np.isfinite(prec[1:, k + 1]).any() else np.nan,
                                    "precision_hi": np.nanquantile(prec[1:, k + 1], .975) if np.isfinite(prec[1:, k + 1]).any() else np.nan,
                                    "claims_per_event_seed": Y[0, k + 1] / N, "precision_micro": mprec[0, k + 1],
                                    "n_responding_event_seeds": int(D[0, k + 1])})
            cmax = D[:, -1]
            area = seg_integral(D, M, cmax)
            with np.errstate(invalid="ignore", divide="ignore"):
                aurc_own = 1.0 - area / cmax
            c_aurc = ci(aurc_own)
            aurc_rows.append({"model": arm[0], "cond": arm[1], "det": arm[2], "score": score_name,
                              "cov_max": cmax[0] / N, "aurc_own": c_aurc["est"], "aurc_own_lo": c_aurc["lo"], "aurc_own_hi": c_aurc["hi"]})
            if score_name == "agreement":
                pu = pure[arm]
                stored = tv_prec.get(arm, (None, None, None))
                el = dfa[dfa["eligible"]]
                desc_rows.append({"model": arm[0], "cond": arm[1], "det": arm[2],
                                  "stored_abstain_sample_frac": stored[1],
                                  "recount_share_samples_with_abstain_claim": pu[2] / pu[0] if pu[0] else None,
                                  "share_samples_pure_abstain_or_empty": pu[1] / pu[0] if pu[0] else None,
                                  "share_event_seeds_no_eligible_claim": 1 - cmax[0] / N,
                                  "eligible_clustered_claims_per_event_seed": len(el) / N,
                                  "precision_at_full_coverage_event_seed_pooled": (M[0, -1] / D[0, -1]) if D[0, -1] else None,
                                  "stored_TEST_VERDICT_pooled_claim_precision": stored[0]})
    pd.DataFrame(curves_rows).to_csv(out / f"curves{sfx}.csv", index=False)
    pd.DataFrame(aurc_rows).to_csv(out / f"aurc_own_range{sfx}.csv", index=False)
    pd.DataFrame(desc_rows).to_csv(out / f"abstention_descriptive{sfx}.csv", index=False)

    # ---------------- headline comparisons
    mc_rows, yc_rows, ac_rows = [], [], []
    for lora, base in LORA_BASE.items():
        for det in dets:
            A = {"free_text": (base, "free_text", "oracle"), "free_text+abstain": (base, "free_text+abstain", "oracle"),
                 "prompted_tc": (base, "table_cite", det), "prompted_tc+abs": (base, "table_cite+abstain", det),
                 "lora_tc": (lora, "table_cite", det), "lora_tc+abs": (lora, "table_cite+abstain", det)}
            for score_name in ("agreement", "self_conf"):
                X = {n: S[(a, score_name)] for n, a in A.items() if (a, score_name) in S}
                cL = X["lora_tc+abs"]["D"][:, -1] / N
                yL = X["lora_tc+abs"]["Y"][:, -1] / N
                trio = ["free_text", "prompted_tc+abs", "lora_tc+abs"]
                cstar = np.min(np.stack([X[n]["D"][:, -1] for n in trio]), axis=0) / N
                # AURC on common range
                aur = {}
                for n, x in X.items():
                    with np.errstate(invalid="ignore", divide="ignore"):
                        aur[n] = 1.0 - seg_integral(x["D"], x["M"], cstar * N) / (cstar * N)
                for n in X:
                    c = ci(aur[n])
                    ac_rows.append({"base": base, "lora": lora, "det": det, "score": score_name, "arm": n, "c_star": cstar[0],
                                    "aurc_common": c["est"], "lo": c["lo"], "hi": c["hi"], "n_finite_draws": c["n_finite_draws"]})
                for a1, a0 in (("lora_tc+abs", "prompted_tc+abs"), ("lora_tc+abs", "free_text"), ("prompted_tc+abs", "free_text"),
                               ("lora_tc", "prompted_tc")):
                    c = ci(aur[a1] - aur[a0])
                    ac_rows.append({"base": base, "lora": lora, "det": det, "score": score_name, "arm": f"{a1} - {a0}",
                                    "c_star": cstar[0], "aurc_common": c["est"], "lo": c["lo"], "hi": c["hi"], "n_finite_draws": c["n_finite_draws"]})
                grid = [("c_L", cL)] + [(f"{g:.2f}", np.full(B + 1, g)) for g in COV_GRID_FIXED]
                for gname, gv in grid:
                    pv = {n: seg_value(x["D"], x["M"], gv * N) for n, x in X.items()}
                    for n in X:
                        c = ci(pv[n])
                        mc_rows.append({"base": base, "lora": lora, "det": det, "score": score_name, "coverage_point": gname,
                                        "coverage": gv[0], "arm": n, "precision": c["est"], "lo": c["lo"], "hi": c["hi"],
                                        "n_finite_draws": c["n_finite_draws"]})
                    for a1, a0 in (("lora_tc+abs", "prompted_tc+abs"), ("lora_tc+abs", "free_text"), ("prompted_tc+abs", "free_text"),
                                   ("lora_tc", "prompted_tc")):
                        c = ci(pv[a1] - pv[a0])
                        mc_rows.append({"base": base, "lora": lora, "det": det, "score": score_name, "coverage_point": gname,
                                        "coverage": gv[0], "arm": f"{a1} - {a0}", "precision": c["est"], "lo": c["lo"], "hi": c["hi"],
                                        "n_finite_draws": c["n_finite_draws"]})
                ygrid = [("Y_L", yL)] + [(f"{g:.0f}", np.full(B + 1, g)) for g in YIELD_GRID_FIXED]
                for gname, gv in ygrid:
                    pv = {n: seg_value(x["Y"], x["C"], gv * N) for n, x in X.items()}
                    for n in X:
                        c = ci(pv[n])
                        yc_rows.append({"base": base, "lora": lora, "det": det, "score": score_name, "yield_point": gname,
                                        "claims_per_event_seed": gv[0], "arm": n, "precision_micro": c["est"], "lo": c["lo"],
                                        "hi": c["hi"], "n_finite_draws": c["n_finite_draws"]})
                    for a1, a0 in (("lora_tc+abs", "prompted_tc+abs"), ("lora_tc+abs", "free_text"), ("prompted_tc+abs", "free_text")):
                        c = ci(pv[a1] - pv[a0])
                        yc_rows.append({"base": base, "lora": lora, "det": det, "score": score_name, "yield_point": gname,
                                        "claims_per_event_seed": gv[0], "arm": f"{a1} - {a0}", "precision_micro": c["est"],
                                        "lo": c["lo"], "hi": c["hi"], "n_finite_draws": c["n_finite_draws"]})
            log("done", base, det)
    pd.DataFrame(mc_rows).to_csv(out / f"matched_coverage{sfx}.csv", index=False)
    pd.DataFrame(yc_rows).to_csv(out / f"matched_yield{sfx}.csv", index=False)
    pd.DataFrame(ac_rows).to_csv(out / f"aurc_common_range{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
