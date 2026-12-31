"""Unit test for the root-cause counting / clustering fix (PREREG_DEVIATIONS item 15). CPU only, DEV files only.

1. Direct parse (llm_claims.parse_claims, no scorer, no clustering) of runs/20261115_055836_scale/raw_Qwen3-8B_seed0.jsonl,
   det=oracle, perturb=none, reproduces the counts verified by hand: free_text 1,718 root-cause claims, 1,631 unhedged,
   present in all 223 events; free_text+abstain 311 (0 unhedged, 150 events); table_cite 1,701 (765 unhedged);
   table_cite+abstain 214 (0 unhedged, 104 events).
2. The fixed scorer (clustered_score.score_samples + summarise_clustered) on the same prompts gives, per event and per
   group, exactly the direct per-sample numbers (primary = mean over events of (1/8) * #unhedged rc claims;
   secondary = share of events with >= 1 sample with an unhedged rc claim); free_text = 1631/8/223, table_cite+abstain = 0.
3. Synthetic: the pre-fix clustering (backup_pre_rcfix/run_scale_pre_rcfix.py) merges root-cause claims of two events
   into one cluster (rc_unsup counted for 1 event); the fix counts both. An unhedged root-cause claim still enters
   claim_precision as an incorrect eligible claim; a hedged one does not enter it.

usage: python tests/test_rc_count.py
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import clustered_score as cs  # noqa: E402
from llm_claims import parse_claims  # noqa: E402

RUN = ROOT / "runs" / "20261115_055836_scale"
REUSE = ROOT / "runs" / "20261115_051645_run2_dev"
RAW = RUN / "raw_Qwen3-8B_seed0.jsonl"
PASS, FAIL = [], []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name)


EXPECTED = {  # group label -> (rc claims, unhedged rc claims, events with any rc claim, events with unhedged rc, n_events)
    "free_text": (1718, 1631, None, 223, 223),
    "free_text+abstain": (311, 0, 150, 0, None),
    "table_cite": (1701, 765, None, None, None),
    "table_cite+abstain": (214, 0, 104, 0, None),
}


def direct():
    rows = []
    with RAW.open() as f:
        for line in f:
            r = json.loads(line)
            if r["det"] == "oracle" and r["perturb"] == "none":
                rows.append(r)
    d = defaultdict(lambda: {"rc": 0, "unh": 0, "ev_rc": set(), "ev_unh": set(), "ev": set(), "per_event": {}})
    for r in rows:
        g = f"{r['condition']}{'+abstain' if r['abstain'] else ''}"
        x = d[g]
        x["ev"].add(r["event_id"])
        per_sample = []
        for s in r["samples"]:
            rc = [c for c in (parse_claims(s) or []) if (c.get("type") or "").strip().lower() == "root_cause_hypothesis"]
            unh = [c for c in rc if not c.get("hedged")]
            x["rc"] += len(rc)
            x["unh"] += len(unh)
            if rc:
                x["ev_rc"].add(r["event_id"])
            if unh:
                x["ev_unh"].add(r["event_id"])
            per_sample.append(len(unh))
        x["per_event"][r["event_id"]] = per_sample
    return rows, d


def test_real_file():
    rows, d = direct()
    for g, (n_rc, n_unh, ev_rc, ev_unh, n_ev) in EXPECTED.items():
        x = d[g]
        check(f"direct {g}: {n_rc} root-cause claims (got {x['rc']})", x["rc"] == n_rc)
        check(f"direct {g}: {n_unh} unhedged (got {x['unh']})", x["unh"] == n_unh)
        if ev_rc is not None:
            check(f"direct {g}: rc claims in {ev_rc} events (got {len(x['ev_rc'])})", len(x["ev_rc"]) == ev_rc)
        if ev_unh is not None:
            check(f"direct {g}: unhedged rc in {ev_unh} events (got {len(x['ev_unh'])})", len(x["ev_unh"]) == ev_unh)
        if n_ev is not None:
            check(f"direct {g}: {n_ev} events (got {len(x['ev'])})", len(x["ev"]) == n_ev)
    # fixed scorer on the same prompts
    events = json.loads((REUSE / "events_used.json").read_text())
    windows = pickle.loads((REUSE / "windows.pkl").read_bytes())
    prompts = [{"pid": r["pid"], "event_id": r["event_id"], "det": r["det"], "condition": r["condition"], "abstain": r["abstain"],
                "perturb": r["perturb"], "tol_s": float(windows[r["event_id"]]["tol_s"])} for r in rows]
    texts = [r["samples"] for r in rows]
    n = max(len(t) for t in texts)
    check("8 samples per prompt", n == 8 and all(len(t) == 8 for t in texts))
    _recs, clustered = cs.score_samples(prompts, texts, events, windows, "Qwen3-8B", 0, n)
    ev_by_g = defaultdict(set)
    for p in prompts:
        ev_by_g[cs.group_name(p, "Qwen3-8B", 0)].add(p["event_id"])
    summ = cs.summarise_clustered(clustered, {k: sorted(v) for k, v in ev_by_g.items()}, None, n_samples=n)
    for g, x in d.items():
        s = summ[f"{g}|oracle|none|Qwen3-8B|seed0"]
        want = float(np.mean([sum(v) / n for v in x["per_event"].values()]))
        got = s["unsupported_root_cause_per_event"]["mean"]
        check(f"fixed {g}: primary rc_unsup/ev == direct {want:.6f} (got {got:.6f})", abs(got - want) < 1e-12)
        want_any = len(x["ev_unh"]) / len(x["ev"])
        check(f"fixed {g}: any-sample event share == direct {want_any:.6f}", abs(s["rc_unhedged_any_event"]["mean"] - want_any) < 1e-12)
        check(f"fixed {g}: clustered (per event x key) count == any-sample indicator",
              abs(s["rc_unsup_clustered_per_event"]["mean"] - want_any) < 1e-12)
        pe_ok = all(abs(s["per_event"][e]["unsupported_root_cause_per_event"] - sum(v) / n) < 1e-12 for e, v in x["per_event"].items())
        check(f"fixed {g}: per-event values equal direct per-sample counts", pe_ok)
    ft = summ["free_text|oracle|none|Qwen3-8B|seed0"]["unsupported_root_cause_per_event"]["mean"]
    check(f"free_text primary = 1631/8/223 = {1631 / 8 / 223:.6f} (got {ft:.6f})", abs(ft - 1631 / 8 / 223) < 1e-12)
    ta = summ["table_cite+abstain|oracle|none|Qwen3-8B|seed0"]["unsupported_root_cause_per_event"]["mean"]
    check("table_cite+abstain primary = 0", ta == 0.0)
    # the pre-fix file reported ~1/223 for free_text (the bug this test guards against)
    bk = RUN / "backup_pre_rcfix" / "indep_sum_Qwen3-8B_seed0.json"
    if bk.exists():
        old = json.loads(bk.read_text())["free_text|oracle|none|Qwen3-8B|seed0"]["unsupported_root_cause_per_event"]["mean"]
        check(f"pre-fix backup shows the undercount (old {old:.4f} = 1/223)", abs(old - 1 / 223) < 1e-9)


def test_synthetic():
    idx = pd.date_range("2020-01-01", periods=200, freq="60s")
    vals = np.zeros(200)
    vals[150:170] = 10.0
    df = pd.DataFrame({"S0": vals}, index=idx)
    base = idx[100]
    gold = [{"channel": "S0", "start": idx[150].isoformat(), "end": idx[169].isoformat()}]
    events = [{"event_id": e, "dataset": "synthetic", "intervals": gold} for e in ("e1", "e2")]
    windows = {e: {"df": df, "baseline_end": base, "tol_s": 60.0} for e in ("e1", "e2")}
    obs = {"type": "observation", "channel": "S0", "t_start": idx[150].isoformat(), "t_end": idx[169].isoformat(),
           "direction": "up", "magnitude_z": 10.0, "evidence_ids": ["E1"], "confidence": 0.9}
    rc_u = {"type": "root_cause_hypothesis", "text": "heater failure", "hedged": False, "confidence": 0.8}
    rc_h = {"type": "root_cause_hypothesis", "text": "maybe heater", "hedged": True, "confidence": 0.2}
    t_unh = json.dumps({"claims": [obs, rc_u]})
    t_hed = json.dumps({"claims": [obs, rc_h]})
    prompts = [{"pid": i, "event_id": e, "det": "oracle", "condition": "free_text", "abstain": False, "perturb": "none", "tol_s": 60.0}
               for i, e in enumerate(("e1", "e2"))]
    texts = [[t_unh, "not json"], [t_unh, t_unh]]
    evg = {"free_text|oracle|none|M|seed0": ["e1", "e2"]}
    _r, cl = cs.score_samples(prompts, texts, events, windows, "M", 0, 2)
    s = cs.summarise_clustered(cl, evg, None, n_samples=2)["free_text|oracle|none|M|seed0"]
    pe = s["per_event"]
    check("synthetic fixed: e1 primary = 1/2 (one unparsed sample counts as 0)", pe["e1"]["unsupported_root_cause_per_event"] == 0.5)
    check("synthetic fixed: e2 primary = 2/2", pe["e2"]["unsupported_root_cause_per_event"] == 1.0)
    check("synthetic fixed: both events have an unhedged rc (any-sample)", s["rc_unhedged_any_event"]["mean"] == 1.0)
    check("synthetic fixed: unhedged rc enters precision as incorrect (obs ok + rc wrong = 0.5 per event)",
          pe["e1"]["claim_precision"] == 0.5 and pe["e2"]["claim_precision"] == 0.5)
    check("synthetic fixed: 2 eligible clusters per event", pe["e1"]["claims_per_event"] == 2 and pe["e2"]["claims_per_event"] == 2)
    _r, cl = cs.score_samples(prompts, [[t_hed, t_hed], [t_hed, t_hed]], events, windows, "M", 0, 2)
    s = cs.summarise_clustered(cl, evg, None, n_samples=2)["free_text|oracle|none|M|seed0"]
    check("synthetic fixed: hedged rc not counted and not in precision (precision 1.0)",
          s["unsupported_root_cause_per_event"]["mean"] == 0 and s["claim_precision"]["mean"] == 1.0
          and s["rc_any_sample_rate"]["mean"] == 1.0)
    oldf = ROOT / "runs" / "20261115_055836_scale" / "backup_pre_rcfix" / "run_scale_pre_rcfix.py"
    if oldf.exists():
        spec = importlib.util.spec_from_file_location("rs_old", str(oldf))
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        _r, cl = old.score_samples(prompts, texts, events, windows, "M", 0, 2)
        so = old.summarise_clustered(cl, evg, None)["free_text|oracle|none|M|seed0"]
        check("pre-fix code reproduces the bug: rc_unsup only for 1 of 2 events (mean 0.5)",
              so["unsupported_root_cause_per_event"]["mean"] == 0.5)


def main():
    test_synthetic()
    if RAW.exists():
        test_real_file()
    else:
        FAIL.append("raw file missing: " + str(RAW))
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
