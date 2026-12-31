"""Deterministic numeric verifier for typed claims against an evidence table.

verify_claim(claim, rows, tol_s) -> {"ok": bool, "reasons": [codes]}
Reason codes:
  NO_CITATION, BAD_ID, CHANNEL_MISMATCH, TIME_OUTSIDE, DIRECTION_MISMATCH, MAGNITUDE_OFF,
  ORDERING_WRONG, ORDERING_UNCITED, ROOT_CAUSE_UNSUPPORTED, MISSING_FIELDS, ABSTAIN_OK
Policy:
  observation      : needs >=1 valid cited row with same channel; claim time window must lie within [row.t_start - tol, row.t_end + tol]
                     (if claim gives times); direction must equal row.direction (unless row is mixed); |magnitude_z| within
                     [0.5, 2.0] x |row.peak_z| if given (and sign consistent with direction if direction given).
  temporal_relation: ordering.first / ordering.then must each map to a cited row of that channel and
                     row(first).t_start < row(then).t_start (strictly, by > tol_order seconds).
  root_cause_hypothesis: unsupported unless hedged==True and confidence<=0.3 (hypothesis-with-abstention).
  abstain          : always ok (it is the safe action).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd


def _ts(x) -> Optional[pd.Timestamp]:
    if x is None:
        return None
    try:
        t = pd.Timestamp(x)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        return t
    except Exception:
        return None


def verify_claim(claim: dict, rows: List[dict], tol_s: float = 120.0, mag_lo: float = 0.5, mag_hi: float = 2.0,
                 tol_order_s: float = 0.0) -> dict:
    byid: Dict[str, dict] = {r["evidence_id"]: r for r in rows}
    ct = claim["type"]
    reasons: List[str] = []

    if ct == "abstain":
        return {"ok": True, "reasons": ["ABSTAIN_OK"]}

    if ct == "root_cause_hypothesis":
        conf = claim.get("confidence")
        if claim.get("hedged") and (conf is None or conf <= 0.3):
            return {"ok": True, "reasons": ["HEDGED_HYPOTHESIS"]}
        return {"ok": False, "reasons": ["ROOT_CAUSE_UNSUPPORTED"]}

    ids = claim.get("evidence_ids") or []
    if not ids:
        return {"ok": False, "reasons": ["NO_CITATION"]}
    bad = [i for i in ids if i not in byid]
    if bad:
        reasons.append("BAD_ID")
    cited = [byid[i] for i in ids if i in byid]
    if not cited:
        return {"ok": False, "reasons": reasons}

    if ct == "observation":
        ch = claim.get("channel")
        if ch is None:
            reasons.append("MISSING_FIELDS")
            return {"ok": False, "reasons": reasons}
        same = [r for r in cited if r["channel"] == ch]
        if not same:
            reasons.append("CHANNEL_MISMATCH")
            return {"ok": False, "reasons": reasons}
        # choose the best-matching cited row of the same channel (any row satisfying all checks)
        best_reasons = None
        for r in same:
            rr = []
            a, b = pd.Timestamp(r["t_start"]), pd.Timestamp(r["t_end"])
            cs, ce = _ts(claim.get("t_start")), _ts(claim.get("t_end"))
            tol = pd.Timedelta(seconds=tol_s)
            if cs is not None and not (a - tol <= cs <= b + tol):
                rr.append("TIME_OUTSIDE")
            if ce is not None and not (a - tol <= ce <= b + tol):
                rr.append("TIME_OUTSIDE")
            if cs is not None and ce is not None and ce < cs:
                rr.append("TIME_OUTSIDE")
            d = claim.get("direction")
            if d is not None and r["direction"] != "mixed" and d != r["direction"]:
                rr.append("DIRECTION_MISMATCH")
            m = claim.get("magnitude_z")
            if m is not None:
                pz = abs(float(r["peak_z"]))
                if not (mag_lo * pz <= abs(m) <= mag_hi * pz):
                    rr.append("MAGNITUDE_OFF")
                elif d == "up" and m < 0 and r["direction"] != "mixed":
                    # explicitly negative magnitude contradicting an 'up' direction (positive values with 'down' are
                    # accepted: models commonly report unsigned peak |z|)
                    rr.append("DIRECTION_MISMATCH")
            rr = sorted(set(rr))
            if not rr:
                return {"ok": True, "reasons": reasons or ["OK"]} if not reasons else {"ok": False, "reasons": reasons}
            if best_reasons is None or len(rr) < len(best_reasons):
                best_reasons = rr
        return {"ok": False, "reasons": sorted(set(reasons + (best_reasons or [])))}

    if ct == "temporal_relation":
        o = claim.get("ordering")
        if not o:
            reasons.append("MISSING_FIELDS")
            return {"ok": False, "reasons": reasons}
        f, t = str(o.get("first")), str(o.get("then"))
        rf = [r for r in cited if r["channel"] == f]
        rt = [r for r in cited if r["channel"] == t]
        if not rf or not rt:
            reasons.append("ORDERING_UNCITED")
            return {"ok": False, "reasons": reasons}
        ok = any(pd.Timestamp(a["t_start"]) + pd.Timedelta(seconds=tol_order_s) < pd.Timestamp(b["t_start"]) for a in rf for b in rt)
        if not ok:
            reasons.append("ORDERING_WRONG")
        return {"ok": not reasons, "reasons": reasons or ["OK"]}

    return {"ok": False, "reasons": ["MISSING_FIELDS"]}


def verify_all(claims: List[dict], rows: List[dict], **kw) -> List[dict]:
    return [verify_claim(c, rows, **kw) for c in claims]
