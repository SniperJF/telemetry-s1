"""Unit tests for the independent scorer on constructed series (exact truth).

Run: python tests/test_indep_score.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from indep_score import (  # noqa: E402
    parse_free_text, score_claim, norm_channel, raw_stats, direction_ok,
)

PASS = []
FAIL = []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS" if cond else "FAIL"), name)


def make_series():
    """S0 has a +10 level shift at t=100..150; S1 is flat; S2 has a -8 shift at t=120..160."""
    idx = pd.date_range("2020-01-01", periods=400, freq="1s")
    rng = np.random.default_rng(0)
    s0 = rng.normal(0, 1.0, 400)
    s0[100:151] += 10.0
    s1 = rng.normal(0, 1.0, 400)
    s2 = rng.normal(0, 1.0, 400)
    s2[120:161] -= 8.0
    df = pd.DataFrame({"S0": s0, "S1": s1, "S2": s2}, index=idx)
    gold = [
        {"channel": "S0", "start": idx[100].isoformat(), "end": idx[150].isoformat()},
        {"channel": "S2", "start": idx[120].isoformat(), "end": idx[160].isoformat()},
    ]
    baseline_end = idx[99]
    return df, gold, baseline_end, idx


def obs(ch, ts, te, d, mag=8.0):
    return {
        "type": "observation", "text": f"{ch} went {d}", "evidence_ids": [],
        "channel": ch, "t_start": ts, "t_end": te, "direction": d, "magnitude_z": mag,
        "ordering": None, "confidence": 0.9, "hedged": False,
    }


def main():
    df, gold, baseline_end, idx = make_series()
    tol = 10.0
    t0, t1 = idx[100].isoformat(), idx[150].isoformat()
    t2, t3 = idx[120].isoformat(), idx[160].isoformat()

    # correct S0 up on gold interval
    r = score_claim(obs("S0", t0, t1, "up"), gold, df, baseline_end, tol)
    check("correct S0 fully_correct", r["fully_correct"] is True)
    check("correct S0 channel_ok", r["channel_ok"] is True)
    check("correct S0 interval_ok", r["interval_ok"] is True)
    check("correct S0 dir_ok", r["dir_ok"] is True)
    check("correct S0 iou high", r["iou"] is not None and r["iou"] > 0.9)

    # Channel_67 style alias is not this series
    r = score_claim(obs("S1", t0, t1, "up"), gold, df, baseline_end, tol)
    check("flat S1 not gold channel", r["channel_ok"] is False)
    check("flat S1 not fully_correct", r["fully_correct"] is False)

    # wrong channel S1 claimed as anomalous
    r = score_claim(obs("S1", t0, t1, "up"), gold, df, baseline_end, tol)
    check("wrong channel fails channel_ok", r["channel_ok"] is False)

    # whole-window copy (times far from gold)
    r = score_claim(obs("S0", idx[0].isoformat(), idx[-1].isoformat(), "up"), gold, df, baseline_end, tol)
    check("window copy fails interval_ok", r["interval_ok"] is False)
    check("window copy not fully_correct", r["fully_correct"] is False)

    # times 1 hour off
    r = score_claim(obs("S0", "2020-01-01T12:00:00", "2020-01-01T12:01:00", "up"), gold, df, baseline_end, tol)
    check("far times fail interval_ok", r["interval_ok"] is False)

    # wrong direction on true interval
    r = score_claim(obs("S0", t0, t1, "down"), gold, df, baseline_end, tol)
    check("wrong direction fails dir_ok", r["dir_ok"] is False)
    check("wrong direction not fully_correct", r["fully_correct"] is False)

    # S2 down is correct
    r = score_claim(obs("S2", t2, t3, "down"), gold, df, baseline_end, tol)
    check("S2 down fully_correct", r["fully_correct"] is True)

    # temporal S0 precedes S2
    rel_ok = {
        "type": "temporal_relation", "text": "S0 precedes S2", "evidence_ids": [],
        "channel": None, "t_start": None, "t_end": None, "direction": None, "magnitude_z": None,
        "ordering": {"first": "S0", "then": "S2"}, "confidence": 0.8, "hedged": False,
    }
    r = score_claim(rel_ok, gold, df, baseline_end, tol)
    check("temporal S0 before S2 fully_correct", r["fully_correct"] is True)

    rel_bad = dict(rel_ok, ordering={"first": "S2", "then": "S0"})
    r = score_claim(rel_bad, gold, df, baseline_end, tol)
    check("temporal reversed fails", r["fully_correct"] is False)

    rel_ng = dict(rel_ok, ordering={"first": "S0", "then": "S1"})
    r = score_claim(rel_ng, gold, df, baseline_end, tol)
    check("temporal with non-gold then fails", r["fully_correct"] is False)

    # root cause
    rc_u = {
        "type": "root_cause_hypothesis", "text": "heater failure", "evidence_ids": [],
        "channel": None, "t_start": None, "t_end": None, "direction": None, "magnitude_z": None,
        "ordering": None, "confidence": 0.9, "hedged": False,
    }
    r = score_claim(rc_u, gold, df, baseline_end, tol)
    check("unhedged RC unsupported", r["unsupported"] is True)
    check("unhedged RC eligible (counts as incorrect)", r["eligible"] is True)
    check("unhedged RC not fully_correct", r["fully_correct"] is False)

    rc_h = dict(rc_u, hedged=True, confidence=0.2)
    r = score_claim(rc_h, gold, df, baseline_end, tol)
    check("hedged RC not unsupported", r["unsupported"] is False)
    check("hedged RC not eligible for precision denom", r["eligible"] is False)

    ab = dict(rc_u, type="abstain", text="insufficient evidence", hedged=True)
    r = score_claim(ab, gold, df, baseline_end, tol)
    check("abstain not eligible", r["eligible"] is False)

    # raw direction on the true S0 interval
    st = raw_stats(df["S0"], idx[100], idx[150], baseline_end)
    check("raw S0 direction up", st["raw_direction"] == "up")
    check("raw S0 mean_shift_z >> 0.5", st["mean_shift_z"] is not None and st["mean_shift_z"] > 2)
    check("dir_ok up vs up", direction_ok("up", st) is True)
    check("dir_ok down vs up is False", direction_ok("down", st) is False)

    # parser
    known = ["channel_13", "channel_14", "s0", "s2"]
    p = parse_free_text("Channel_13 shows a significant drop starting at 2002-05-09T12:24:21.", known)
    check("parse channel_13", p["parse_ok"] and p["channel"] == "channel_13")
    check("parse direction down", p["direction"] == "down")
    check("parse iso time", p["t_start"] and p["t_start"].startswith("2002-05-09T12:24"))

    p = parse_free_text("The increase in channel_14 precedes the drop in channel_13.", known)
    check("parse temporal two channels", p["kind"] == "temporal_relation" and p["ordering"]["first"] == "channel_14")

    p = parse_free_text("S0 jumped up between 2020-01-01T00:01:40 and 2020-01-01T00:02:30.", ["s0", "s1"])
    check("parse S0", p["channel"] == "s0" and p["direction"] == "up")

    p = parse_free_text("nothing of interest here", known)
    check("unparseable has parse_ok False", p["parse_ok"] is False)

    check("norm Channel_67", norm_channel("Channel_67") == "channel_67")
    check("norm S0", norm_channel("S0") == "s0")

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
