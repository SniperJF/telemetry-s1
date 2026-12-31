"""Scorer-robustness tests (2026-11-15 fix): malformed / out-of-range / unsliceable time windows must be scored as
UNSUPPORTED (incorrect, eligible, never excluded) and must never crash the scorer; non-monotonic indexes are handled.

Run: python tests/test_scorer_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import indep_score  # noqa: E402
from indep_score import (  # noqa: E402
    score_claim, raw_stats, classify_times, malformed_counter, summarise_groups, SliceError, MALFORMED_KINDS,
)
import run_scale  # noqa: E402
from run_scale import safe_claim_key, claim_key, _unscoreable, score_samples, summarise_clustered, malformed_report  # noqa: E402
from test_indep_score import make_series, obs  # noqa: E402

PASS, FAIL = [], []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS" if cond else "FAIL"), name)


def unsupported(r):
    return (r["fully_correct"] is False and r["eligible"] is True and r["interval_ok"] is False
            and r["dir_ok"] is False and r["mag_ok"] is False and r["iou"] == 0.0 and r["onset_err_s"] is None)


def main():
    df, gold, baseline_end, idx = make_series()
    tol = 10.0
    t0, t1 = idx[100].isoformat(), idx[150].isoformat()
    good = score_claim(obs("S0", t0, t1, "up"), gold, df, baseline_end, tol)
    check("baseline correct claim still fully_correct", good["fully_correct"] is True and good["malformed"] is None)

    # 1. the crash case: year-0202 timestamp (micro-second unit) against a datetime64[ns] index
    bad = obs("S0", "0202-02-19T19:20:30", "0202-02-19T19:50:30", "up")
    try:
        r = score_claim(bad, gold, df, baseline_end, tol)
        check("year-0202 window does not raise", True)
    except Exception as e:  # pragma: no cover
        r = None
        check(f"year-0202 window does not raise ({type(e).__name__})", False)
    if r is not None:
        check("year-0202 window is out_of_range", r["malformed"] == "out_of_range")
        check("year-0202 window scored unsupported, still eligible", unsupported(r))
        check("year-0202 keeps channel_ok (channel is still checked)", r["channel_ok"] is True)
    # mixed: one good + one malformed timestamp
    r = score_claim(obs("S0", "0202-02-19T19:20:30", t1, "up"), gold, df, baseline_end, tol)
    check("one malformed endpoint => out_of_range unsupported", r["malformed"] == "out_of_range" and unsupported(r))

    # 2. unparseable strings / non-string junk
    for v in ("not-a-time", "12:34:56:78:90", {"weird": 1}, [1, 2], "2020-13-45T99:99:99"):
        r = score_claim(obs("S0", v, v, "up"), gold, df, baseline_end, tol)
        check(f"unparseable {v!r} => unparseable unsupported", r["malformed"] == "unparseable" and unsupported(r))
    r = score_claim(obs("S0", t0, "garbage", "up"), gold, df, baseline_end, tol)
    check("good t_start + unparseable t_end => unparseable", r["malformed"] == "unparseable" and unsupported(r))

    # 3. reversed window => unsliceable
    r = score_claim(obs("S0", t1, t0, "up"), gold, df, baseline_end, tol)
    check("reversed window => unsliceable unsupported", r["malformed"] == "unsliceable" and unsupported(r))

    # 4. outside the event data range (beyond +tol) => out_of_range; inside the tol slack => not malformed
    far = (idx[-1] + pd.Timedelta(seconds=3600)).isoformat()
    r = score_claim(obs("S0", t0, far, "up"), gold, df, baseline_end, tol)
    check("t_end 1h past the window => out_of_range unsupported", r["malformed"] == "out_of_range" and unsupported(r))
    r = score_claim(obs("S0", (idx[0] - pd.Timedelta(seconds=3600)).isoformat(), t1, "up"), gold, df, baseline_end, tol)
    check("t_start 1h before the window => out_of_range", r["malformed"] == "out_of_range")
    r = score_claim(obs("S0", t0, (idx[-1] + pd.Timedelta(seconds=5)).isoformat(), "up"), gold, df, baseline_end, tol)
    check("t_end 5s past the window (tol 10s) => not malformed", r["malformed"] is None)
    r = score_claim(obs("S0", "2002-05-09T12:24:21", "2002-05-09T12:30:00", "up"), gold, df, baseline_end, tol)
    check("timestamp from another decade => out_of_range", r["malformed"] == "out_of_range" and unsupported(r))
    # missing t_start is not malformed (no window claimed) but is still unsupported as before
    r = score_claim(obs("S0", None, None, "up"), gold, df, baseline_end, tol)
    check("missing times => not malformed, time_status missing, not fully_correct",
          r["malformed"] is None and r["time_status"] == "missing" and r["fully_correct"] is False and r["eligible"])
    check("missing times keep iou None (unchanged behaviour)", r["iou"] is None)

    # 5. non-monotonic index: scrambled df must score like the sorted df and must not be mutated
    perm = np.random.default_rng(1).permutation(len(df))
    df_shuf = df.iloc[perm]
    check("shuffled df is non-monotonic", not df_shuf.index.is_monotonic_increasing)
    r1 = score_claim(obs("S0", t0, t1, "up"), gold, df_shuf, baseline_end, tol)
    check("non-monotonic index: correct claim fully_correct", r1["fully_correct"] is True)
    check("non-monotonic index: same mean_shift_z as sorted", abs(r1["mean_shift_z"] - good["mean_shift_z"]) < 1e-9)
    check("non-monotonic index not mutated by scorer", not df_shuf.index.is_monotonic_increasing)
    r2 = score_claim(obs("S0", t0, t1, "down"), gold, df_shuf, baseline_end, tol)
    check("non-monotonic index: wrong direction still fails", r2["fully_correct"] is False and r2["malformed"] is None)
    st = raw_stats(df_shuf["S0"], idx[100], idx[150], baseline_end)
    st0 = raw_stats(df["S0"], idx[100], idx[150], baseline_end)
    check("raw_stats identical on sorted vs scrambled series", st["n_seg"] == st0["n_seg"] and st["peak_z"] == st0["peak_z"])
    # non-monotonic + out-of-range label (the exact production crash) must not raise
    try:
        r = score_claim(bad, gold, df_shuf, baseline_end, tol)
        check("non-monotonic + year-0202 => unsupported, no exception", r["malformed"] in MALFORMED_KINDS and unsupported(r))
    except Exception as e:  # pragma: no cover
        check(f"non-monotonic + year-0202 raised {type(e).__name__}", False)

    # 6. raw_stats itself: an unsliceable label raises SliceError (never a bare pandas error)
    try:
        raw_stats(df["S0"], pd.Timestamp("0202-02-19 19:20:30"), pd.Timestamp("0202-02-19 19:50:30"), baseline_end)
        check("raw_stats on year-0202 label: returned (this pandas slices it)", True)
    except SliceError:
        check("raw_stats on year-0202 label raises SliceError", True)
    except Exception as e:
        check(f"raw_stats on year-0202 label raised bare {type(e).__name__}", False)

    # 7. score_observation converts any slicing exception into 'unsliceable' (monkeypatched raw_stats)
    orig = indep_score.raw_stats
    indep_score.raw_stats = lambda *a, **k: (_ for _ in ()).throw(SliceError("boom"))
    try:
        r = score_claim(obs("S0", t0, t1, "up"), gold, df, baseline_end, tol)
        check("slice failure => unsliceable unsupported", r["malformed"] == "unsliceable" and unsupported(r))
    finally:
        indep_score.raw_stats = orig

    # 8. classify_times direct
    cs, ce, s = classify_times({"t_start": t0, "t_end": None}, df, tol)
    check("t_end None copies t_start", s is None and cs == ce)
    check("classify df=None skips range check", classify_times({"t_start": "0202-01-01", "t_end": None}, None, tol)[2] is None)

    # 9. counters and denominators
    rows = [
        dict(group="g", event_id="e1", **score_claim(obs("S0", t0, t1, "up"), gold, df, baseline_end, tol)),
        dict(group="g", event_id="e1", **score_claim(bad, gold, df, baseline_end, tol)),
        dict(group="g", event_id="e1", **score_claim(obs("S0", "junk", "junk", "up"), gold, df, baseline_end, tol)),
        dict(group="g", event_id="e1", **score_claim(obs("S0", t1, t0, "up"), gold, df, baseline_end, tol)),
    ]
    mc = malformed_counter(rows)
    check("counter total 3 / unp 1 / oor 1 / uns 1 over 4 obs claims",
          mc["total"] == 3 and mc["unparseable"] == 1 and mc["out_of_range"] == 1 and mc["unsliceable"] == 1
          and mc["n_observation_claims"] == 4)
    summ = summarise_groups(rows, {"g": ["e1"]})["g"]
    check("claim precision counts malformed in the denominator (1/4)", abs(summ["claim_precision"]["mean"] - 0.25) < 1e-9)
    check("IoU mean counts malformed as 0 (~(1+0+0+0)/4)", abs(summ["iou"]["mean"] - rows[0]["iou"] / 4) < 1e-9)
    check("direction acc counts malformed as wrong (1/4)", abs(summ["direction_acc"]["mean"] - 0.25) < 1e-9)
    check("summary carries malformed_citations", summ["malformed_citations"]["total"] == 3)

    # 10. run_scale guards: claim_key on year-0202 and on junk never raises; unscoreable record shape
    check("claim_key year-0202 ok", isinstance(claim_key(bad, tol), tuple))
    check("safe_claim_key junk ok", isinstance(safe_claim_key(obs("S0", {"x": 1}, None, "up"), tol), tuple))
    u = _unscoreable(obs("S0", t0, t1, "up"), ValueError("x"))
    check("_unscoreable is eligible+unsupported+malformed", u["eligible"] and u["fully_correct"] is False and u["malformed"] == "unsliceable")

    # 11. end-to-end score_samples with a scorer exception injected: no crash, counted, in the denominator
    events = [{"event_id": "e1", "dataset": "synthetic", "intervals": gold}]
    windows = {"e1": {"df": df, "baseline_end": baseline_end, "tol_s": tol}}
    import json
    texts = [[json.dumps({"claims": [obs("S0", t0, t1, "up"), bad, obs("S0", "junk", None, "up")]})]]
    prompts = [{"event_id": "e1", "pid": 0, "det": "oracle", "condition": "table_cite", "abstain": True, "perturb": "none", "tol_s": tol}]
    recs, clustered = score_samples(prompts, texts, events, windows, "M", 0, 1)
    mrep = malformed_report(recs, "M", 0)
    check("score_samples: 3 claims, 2 malformed", len(recs) == 3 and mrep["total"]["total"] == 2)
    s = summarise_clustered(clustered, {"table_cite+abstain|oracle|none|M|seed0": ["e1"]}, mrep["per_group"])
    g = list(s.values())[0]
    check("clustered precision 1/3 (malformed in denominator)", abs(g["claim_precision"]["mean"] - 1 / 3) < 1e-9)
    check("clustered summary carries malformed_citations", g["malformed_citations"]["total"] == 2)
    orig_sc = run_scale.score_claim
    run_scale.score_claim = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected"))
    try:
        recs, clustered = score_samples(prompts, texts, events, windows, "M", 0, 1)
        mrep = malformed_report(recs, "M", 0)
        check("injected scorer exception: no crash, all 3 unsupported and counted",
              len(recs) == 3 and mrep["scorer_exceptions"] == 3 and all(r["score"]["fully_correct"] is False for r in recs))
    finally:
        run_scale.score_claim = orig_sc

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
