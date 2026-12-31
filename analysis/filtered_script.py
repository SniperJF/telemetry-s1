"""Development-tuned FILTERED copy script (Telemetry S1 review fix 1). the authors, 2026-12-30. CPU only, no ML.

Definition (mirrors the LoRA v2 target builder code/src/sft_data.make_target, Appendix C, with the one gold-dependent step,
"keep a row iff the fixed scorer marks its copied claim fully correct", replaced by a deterministic row filter whose
parameters are tuned on the DEVELOPMENT split only; the test split is never read during tuning):
  1. keep an evidence row iff  keep_row(row; theta_det):
       direction rule  : mixed_mode = "keep" (keep mixed rows) or "drop" (drop rows whose direction is "mixed")
       strength        : |peak_z| >= zmin
       width           : duration_s <= dmax_s   (dmax_s = inf allowed)
  2. keep at most K rows, strongest |peak_z| first (LoRA targets: K = 4), then order kept rows by onset (as the targets do);
     one observation claim per kept row, copying channel/t_start/t_end/direction/peak_z and citing the row (same claim
     text and fields as the plain script, kill_test/det_baseline.py);
  3. temporal relation (tr = on/off): at most one, between the first two distinct kept channels in onset order, only if
     their onsets differ strictly (the targets used gold onsets; the script uses the rows' onsets);
  4. if no row is kept: abstain on observations; always: root-cause abstain claim (as in the targets and plain script).
theta_det = (mixed_mode, zmin, dmax_s, K, tr) is chosen separately per detector by grid search on dev to maximise the
event-macro fixed-scorer claim precision, subject to dev coverage >= plain-script dev coverage - 0.05 (the filter may not buy
precision by abstaining on many more events). Ties are broken toward higher dev yield, then toward the simpler rule.
A "sign" mixed_mode (rewrite a mixed row's direction to the sign of its peak z) is NOT part of the primary definition (the
LoRA targets never rewrite a row); it is reported only as a sensitivity variant (--variant sign).

usage:
  python filtered_script.py tune --src SRC --events DEV_E --windows DEV_W --tables DEV_T --out filter_config.json [--variant k4|sign]
Variants (all tuned on dev before any test scoring): k4 = K fixed at 4 and tr on (the exact LoRA-target shape, only the row
filter tuned) -- reported as the headline Appendix C analogue (headline designation made after test scoring, so all three are
reported); "primary" (output name det_filtered_script) = the free grid above; sign = free grid plus mixed_mode "sign"
(sensitivity only).
  python filtered_script.py gen  --config filter_config.json --events E --windows W --tables T --out RAWDIR
"""
from __future__ import annotations
import argparse, itertools, json, math, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

MODEL_NAME = "det_filtered_script"
DIR_WORD = {"up": "rose", "down": "dropped", "mixed": "moved in both directions"}
RC_ABSTAIN = "The telemetry evidence is insufficient to attribute a physical root cause."
DETS = ["oracle", "robust_z", "lstm_telemanom"]
GRID = {
    "mixed_mode": ["keep", "drop"],
    "zmin": [0.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0],
    "dmax_s": [math.inf, 300.0, 600.0, 1200.0, 3600.0, 7200.0, 14400.0],
    "K": [1, 2, 3, 4, 1000],
    "tr": ["on", "off"],
}


def fmt_t(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


def _claim(**kw):
    base = {"type": None, "text": "", "evidence_ids": [], "channel": None, "t_start": None, "t_end": None,
            "direction": None, "magnitude_z": None, "ordering": None, "confidence": 0.9, "hedged": False}
    base.update(kw)
    return base


def row_dir(r, mixed_mode):
    d = r["direction"] if r["direction"] in DIR_WORD else "mixed"
    if d == "mixed" and mixed_mode == "sign":
        d = "up" if float(r["peak_z"]) > 0 else "down"
    return d


def keep_row(r, th):
    d = r["direction"] if r["direction"] in DIR_WORD else "mixed"
    if d == "mixed" and th["mixed_mode"] == "drop":
        return False
    if abs(float(r["peak_z"])) < th["zmin"]:
        return False
    if float(r["duration_s"]) > th["dmax_s"]:
        return False
    return True


def select(rows, th):
    if th.get("weak_rule") and all(abs(float(r["peak_z"])) < 3.0 for r in rows):
        return [], None  # plain script's a-priori weak-evidence rule (used only to reproduce the plain script)
    kept = [r for r in rows if keep_row(r, th)]
    kept.sort(key=lambda r: -abs(float(r["peak_z"])))
    kept = kept[: int(th["K"])]
    kept.sort(key=lambda r: (pd.Timestamp(r["t_start"]), r["channel"]))
    pair = None
    if th["tr"] == "on" and kept:
        first = kept[0]
        nxt = next((r for r in kept[1:] if r["channel"] != first["channel"]), None)
        if nxt is not None and pd.Timestamp(first["t_start"]) < pd.Timestamp(nxt["t_start"]):
            pair = (first, nxt)
    return kept, pair


def make_completion(rows, th):
    kept, pair = select(rows, th)
    claims = []
    for r in kept:
        d = row_dir(r, th["mixed_mode"])
        claims.append(_claim(type="observation",
                             text=f"{r['channel']} {DIR_WORD[d]} between {fmt_t(r['t_start'])} and {fmt_t(r['t_end'])} "
                                  f"(peak z {float(r['peak_z']):.1f}).",
                             evidence_ids=[r["evidence_id"]], channel=r["channel"], t_start=fmt_t(r["t_start"]),
                             t_end=fmt_t(r["t_end"]), direction=d, magnitude_z=float(r["peak_z"]), confidence=0.9))
    if pair:
        a, b = pair
        claims.append(_claim(type="temporal_relation", text=f"The deviation in {a['channel']} precedes the deviation in {b['channel']}.",
                             evidence_ids=[a["evidence_id"], b["evidence_id"]],
                             ordering={"first": a["channel"], "then": b["channel"]}, confidence=0.8))
    if not kept:
        claims.append(_claim(type="abstain", hedged=True,
                             text="None of the evidence rows passes the filter as a checkable deviation; abstaining from observations."))
    claims.append(_claim(type="abstain", hedged=True, text=RC_ABSTAIN))
    return json.dumps({"claims": claims}), not kept


def load(a):
    return (json.loads(Path(a.events).read_text()), pickle.loads(Path(a.windows).read_bytes()),
            json.loads(Path(a.tables).read_text()))


def tune(a):
    sys.path.insert(0, a.src)
    import indep_score as isp
    import clustered_score as cs
    events, windows, tables = load(a)
    modes = ["keep", "drop"] + (["sign"] if a.variant == "sign" else [])
    if a.variant == "sign":
        GRID["mixed_mode"] = modes
    if a.variant in ("k1", "k2", "k3", "k4"):  # LoRA-target shape with K fixed (k4 = exact target shape), one temporal relation
        GRID["K"] = [int(a.variant[1])]
        GRID["tr"] = ["on"]
    cache = {}  # (eid, det, evidence_id, mode) -> (ok, key) ; (eid, f, t) -> ok
    items = defaultdict(list)
    for det in DETS:
        for ev in events:
            rows = tables.get(f"{ev['event_id']}|{det}") or []
            if rows:
                items[det].append(ev)
    ev_by = {e["event_id"]: e for e in events}

    def obs_score(eid, det, r, mode):
        k = (eid, det, r["evidence_id"], "keep" if mode == "drop" else mode)
        if k not in cache:
            w = windows[eid]
            d = row_dir(r, "keep" if mode == "drop" else mode)
            c = _claim(type="observation", channel=r["channel"], t_start=fmt_t(r["t_start"]), t_end=fmt_t(r["t_end"]),
                       direction=d, magnitude_z=float(r["peak_z"]), evidence_ids=[r["evidence_id"]])
            sc = isp.score_claim(c, ev_by[eid].get("intervals") or [], w["df"], w["baseline_end"], float(w["tol_s"]))
            cache[k] = (sc.get("fully_correct") is True, cs.safe_claim_key(c, float(w["tol_s"])))
        return cache[k]

    def tr_score(eid, f, t):
        k = (eid, f, t)
        if k not in cache:
            sc = isp.score_claim(_claim(type="temporal_relation", ordering={"first": f, "then": t}),
                                 ev_by[eid].get("intervals") or [], None, None, 0.0)
            cache[k] = sc.get("fully_correct") is True
        return cache[k]

    def evaluate(det, th):
        precs, ylds, cov = [], [], []
        for ev in items[det]:
            eid = ev["event_id"]
            rows = tables[f"{eid}|{det}"]
            kept, pair = select(rows, th)
            seen, oks = set(), []
            for r in kept:
                ok, key = obs_score(eid, det, r, th["mixed_mode"])
                if key in seen:
                    continue
                seen.add(key); oks.append(ok)
            if pair:
                oks.append(tr_score(eid, pair[0]["channel"], pair[1]["channel"]))
            ylds.append(len(oks)); cov.append(1.0 if oks else 0.0)
            if oks:
                precs.append(float(np.mean(oks)))
        return (float(np.mean(precs)) if precs else 0.0, float(np.mean(cov)), float(np.mean(ylds)), len(precs))

    plain_th = {"mixed_mode": "keep", "zmin": 0.0, "dmax_s": math.inf, "K": 1000, "tr": "on", "weak_rule": True}
    out = {"definition": __doc__, "tuned_on": a.events, "variant": a.variant or "primary", "by_detector": {}}
    for det in DETS:
        p_prec, p_cov, p_yld, p_n = evaluate(det, plain_th)
        best, allres = None, []
        for vals in itertools.product(*GRID.values()):
            th = dict(zip(GRID.keys(), vals))
            prec, cov, yld, n = evaluate(det, th)
            allres.append({**th, "prec": prec, "cov": cov, "yield": yld, "n": n})
            if cov < p_cov - 0.05:
                continue
            simp = (th["mixed_mode"] == "keep") + (th["zmin"] == 0) + (th["dmax_s"] == math.inf) + (th["K"] == 1000) + (th["tr"] == "on")
            score = (round(prec, 6), round(yld, 6), simp)
            if best is None or score > best[0]:
                best = (score, th, prec, cov, yld, n)
        allres.sort(key=lambda x: -x["prec"])
        out["by_detector"][det] = {
            "theta": {k: (None if v == math.inf else v) for k, v in best[1].items()},
            "dev_fixed_precision": best[2], "dev_coverage": best[3], "dev_yield": best[4], "dev_n": best[5],
            "plain_dev": {"fixed_precision": p_prec, "coverage": p_cov, "yield": p_yld, "n": p_n},
            "top10_any_coverage": [{k: (None if v == math.inf else v) for k, v in r.items()} for r in allres[:10]],
            "n_configs": len(allres)}
        print(det, "plain dev %.3f cov %.3f yld %.2f" % (p_prec, p_cov, p_yld), "| best", best[1], "dev %.3f cov %.3f yld %.2f n %d" % best[2:])
    Path(a.out).write_text(json.dumps(out, indent=1))


def gen(a):
    cfg = json.loads(Path(a.config).read_text())
    events, windows, tables = load(a)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prompts, raw, stats, pid = [], [], {}, 0
    for det in DETS:
        th = dict(cfg["by_detector"][det]["theta"])
        th["dmax_s"] = math.inf if th["dmax_s"] is None else th["dmax_s"]
        n_items = n_abst = 0
        for ev in events:
            eid = ev["event_id"]
            rows = tables.get(f"{eid}|{det}") or []
            if not rows:
                continue
            text, abst = make_completion(rows, th)
            p = {"pid": pid, "event_id": eid, "det": det, "condition": "table_cite", "abstain": True, "perturb": "none"}
            prompts.append(p); raw.append(dict(p, seed=0, samples=[text])); pid += 1
            n_items += 1; n_abst += int(abst)
        stats[det] = {"items": n_items, "filter_abstentions": n_abst, "theta": cfg["by_detector"][det]["theta"]}
    name = MODEL_NAME + ("_" + cfg["variant"] if cfg.get("variant") not in (None, "primary") else "")
    (out / "prompts_index.json").write_text(json.dumps(prompts, indent=0))
    with (out / f"raw_{name}_seed0.jsonl").open("w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    (out / "filtered_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "gen"])
    for k in ("src", "events", "windows", "tables", "out", "config", "variant"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    tune(a) if a.mode == "tune" else gen(a)
