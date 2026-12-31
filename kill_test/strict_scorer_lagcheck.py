# SENSITIVITY VARIANT (round 4, 2026-12-30), NOT the frozen strict scorer: identical to strict_scorer.py (e18fbb7) except that
# check (a) also requires a temporal relation's stated lag, if any, to match the table onset gap (lag_ok).
"""STRICT scorer for the Telemetry S1 kill test. Separate from, and never modifying, the frozen official scorer.
Implements kill_test/STRICT_SCORER_SPEC.md (frozen together with this file on branch kill-test).

usage: python strict_scorer.py --src FROZEN_SRC --run RAW_DIR --events E.json --windows W.pkl --tables evidence_tables.json --out OUT.json
"""
from __future__ import annotations
import os

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

MAG_LO, MAG_HI = 0.5, 2.0
CITE_TOL_S = 120.0
Z_RE1 = re.compile(r"z[^0-9\-+]{0,12}([-+]?\d+(?:\.\d+)?)", re.I)
Z_RE2 = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*(?:sigma|z)\b", re.I)


def iou(a0, a1, b0, b1):
    inter = max(0.0, (min(a1, b1) - max(a0, b0)).total_seconds())
    union = (max(a1, b1) - min(a0, b0)).total_seconds()
    return inter / union if union > 0 else 0.0


def minute(t):
    return None if t is None else pd.Timestamp(t).floor("min")


class Strict:
    def __init__(self, isp, norm_channel):
        self.isp = isp
        self.nc = norm_channel

    LAG_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h)\b", re.I)
    LAG_ABS_S, LAG_REL = float(os.environ.get("LAG_ABS_S", "60")), float(os.environ.get("LAG_REL", "0.25"))

    def lag_ok(self, c, rows):
        """SENSITIVITY ONLY (round 4): a temporal relation whose text states a lag must match the table's onset gap
        between the two channels (earliest row start per channel) within max(LAG_ABS_S, LAG_REL * gap)."""
        o = c.get("ordering") or {}
        f, t = self.nc(o.get("first")), self.nc(o.get("then"))
        text = c.get("text") or ""
        vals = []
        for m in self.LAG_RE.finditer(text):
            u = m.group(2).lower(); v = float(m.group(1))
            vals.append(v * (3600 if u.startswith("h") else 60 if u.startswith("m") else 1))
        if not vals:
            return True
        on = {}
        for r in rows:
            ch = self.nc(r["channel"]); ts = pd.Timestamp(r["t_start"])
            if ch in (f, t) and (ch not in on or ts < on[ch]):
                on[ch] = ts
        if f not in on or t not in on:
            return False
        gap = abs((on[t] - on[f]).total_seconds())
        return all(abs(v - gap) <= max(self.LAG_ABS_S, self.LAG_REL * gap) for v in vals)

    def check_a(self, c, rows):
        if (c.get("type") or "").lower() == "temporal_relation":
            return self.lag_ok(c, rows)
        if (c.get("type") or "").lower() != "observation":
            return True
        try:
            m = float(c.get("magnitude_z"))
            if not np.isfinite(m):
                return False
        except Exception:
            return False
        byid = {r["evidence_id"]: r for r in rows}
        ch = self.nc(c.get("channel"))
        cited = [byid[i] for i in (c.get("evidence_ids") or []) if i in byid and self.nc(byid[i]["channel"]) == ch]
        cand = cited or [r for r in rows if self.nc(r["channel"]) == ch]
        if not cand:
            return False
        cs, ce = self.isp._ts(c.get("t_start")), self.isp._ts(c.get("t_end"))
        if cs is not None:
            ce = ce or cs
            R = max(reversed(cand), key=lambda r: iou(cs, ce, pd.Timestamp(r["t_start"]), pd.Timestamp(r["t_end"])))
        else:
            R = max(cand, key=lambda r: abs(float(r["peak_z"])))
        pz = abs(float(R["peak_z"]))
        if not (MAG_LO * pz <= abs(m) <= MAG_HI * pz):
            return False
        d = c.get("direction")
        if d == "up" and R["direction"] == "up" and m < 0:
            return False
        if d == "down" and R["direction"] == "down" and m > 0:
            return False
        return True

    def check_b(self, c, rows):
        ct = (c.get("type") or "").lower()
        if ct == "root_cause_hypothesis":
            return False
        if ct not in ("observation", "temporal_relation"):
            return False
        byid = {r["evidence_id"]: r for r in rows}
        ids = c.get("evidence_ids") or []
        if not ids:
            return False
        if any(i not in byid for i in ids):
            return False
        cited = [byid[i] for i in ids]
        tol = pd.Timedelta(seconds=CITE_TOL_S)
        if ct == "observation":
            ch = self.nc(c.get("channel"))
            cs, ce = self.isp._ts(c.get("t_start")), self.isp._ts(c.get("t_end"))
            if cs is None:
                return False
            ce = ce or cs
            d = c.get("direction")
            for r in cited:
                if self.nc(r["channel"]) != ch:
                    continue
                a, b = pd.Timestamp(r["t_start"]), pd.Timestamp(r["t_end"])
                if not (a - tol <= cs <= b + tol and a - tol <= ce <= b + tol):
                    continue
                if d is not None and r["direction"] != "mixed" and d != r["direction"]:
                    continue
                return True
            return False
        o = c.get("ordering") or {}
        f, t = self.nc(o.get("first")), self.nc(o.get("then"))
        if not f or not t:
            return False
        rf = [r for r in cited if self.nc(r["channel"]) == f]
        rt = [r for r in cited if self.nc(r["channel"]) == t]
        return any(pd.Timestamp(a["t_start"]) < pd.Timestamp(b["t_start"]) for a in rf for b in rt)


    # Deviation 2 (2026-12-30, after freeze and after all strict scoring): the frozen rule reversed the textual order whenever
    # "after" OR "followed by" appeared anywhere before the second channel mention. "A was followed by B" (A first) was
    # therefore read as B first, "B followed A" / "B was preceded by A" were read as B first, and a leading "After A rose, B
    # ..." was reversed. Fixed rule: look at the cue between the first mentions of the two channels (then, if none, at a
    # leading cue before the first mention); default is that the first-mentioned channel is the earlier one.
    REV_BETWEEN = [r"\bpreceded\s+by\b", r"\bfollow(?:s|ed|ing)?\b(?!\s+by\b)", r"\bafter\b", r"\blater\s+than\b",
                   r"\bsubsequent\s+to\b"]
    FWD_BETWEEN = [r"\bfollowed\s+by\b", r"\bprecede[sd]?\b(?!\s+by\b)", r"\bpreceding\b", r"\bbefore\b", r"\bprior\s+to\b",
                   r"\bearlier\s+than\b", r"\bahead\s+of\b", r"\bthen\b", r"\bleading\s+to\b"]

    def tr_earlier(self, text, known, f, t):
        """Normalised name of the channel the sentence says happened first (None if it names fewer than two of f, t)."""
        low = text.lower()
        first_pos = {}
        for ch, pat in self.isp._known_patterns(known):
            n = self.nc(ch)
            if n not in (f, t):
                continue
            for mm in pat.finditer(text):
                if n not in first_pos or mm.start() < first_pos[n][0]:
                    first_pos[n] = (mm.start(), mm.end())
        if len(first_pos) < 2:
            return None
        (a, (a0, a1)), (b, (b0, b1)) = sorted(first_pos.items(), key=lambda kv: kv[1][0])
        between, lead = low[a1:b0], low[:a0]
        hits = []  # (position, direction) of the first cue in the between text
        for pat in self.FWD_BETWEEN:
            m = re.search(pat, between)
            if m:
                hits.append((m.start(), "fwd"))
        for pat in self.REV_BETWEEN:
            m = re.search(pat, between)
            if m:
                hits.append((m.start(), "rev"))
        if hits:
            # "followed by" also matches the generic follow pattern only via the lookahead, so ties cannot occur; take the
            # first cue in reading order
            return a if min(hits)[1] == "fwd" else b
        if re.search(r"\bbefore\b|\bprior\s+to\b", lead):
            return b  # "Before B rose, A dropped": A first
        return a  # includes a leading "After A rose, B ..." and no cue at all

    def check_c(self, c, known):
        ct = (c.get("type") or "").lower()
        if ct == "root_cause_hypothesis":
            return True
        text = str(c.get("text") or "")
        p = self.isp.parse_free_text(text, known)
        if ct == "observation":
            ch = self.nc(c.get("channel"))
            pch = [self.nc(x) for x in p["channels"]]
            if not pch or ch not in pch:
                return False
            times = self.isp.ISO_RE.findall(text)
            if not times:
                return False
            ts, te = self.isp._ts(c.get("t_start")), self.isp._ts(c.get("t_end"))
            if ts is None:
                return False
            te = te or ts
            t0, t1 = self.isp._ts(times[0]), self.isp._ts(times[-1])
            if t0 is None or t1 is None or minute(t0) != minute(ts) or minute(t1) != minute(te):
                return False
            if p["direction"] is not None and p["direction"] != c.get("direction"):
                return False
            zs = Z_RE1.findall(text) or Z_RE2.findall(text)
            if zs:
                try:
                    mj = abs(float(c.get("magnitude_z")))
                except Exception:
                    return False
                zt = abs(float(zs[0]))
                if not (abs(zt - mj) <= 0.15 or abs(zt - mj) <= 0.05 * mj):
                    return False
            return True
        if ct == "temporal_relation":
            o = c.get("ordering") or {}
            f, t = self.nc(o.get("first")), self.nc(o.get("then"))
            pch = [self.nc(x) for x in p["channels"]]
            if not f or not t or f not in pch or t not in pch:
                return False
            if f == t:
                return True  # unchanged from the frozen rule (such claims already fail the fixed scorer)
            return self.tr_earlier(text, known, f, t) == f
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="table_cite,table_cite+abstain")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import run_scale as rs
    import clustered_score as cs
    import indep_score as isp
    from indep_score import bootstrap_ci, norm_channel

    S = Strict(isp, norm_channel)
    events = json.loads(Path(a.events).read_text())
    windows = pickle.loads(Path(a.windows).read_bytes())
    tables = json.loads(Path(a.tables).read_text())
    index = {p["pid"]: p for p in json.loads((Path(a.run) / "prompts_index.json").read_text())}
    conds = set(a.conditions.split(","))
    out = {"spec": "kill_test/STRICT_SCORER_SPEC.md", "groups": {}, "claims": {}}
    for rawf in sorted(Path(a.run).glob("raw_*.jsonl")):
        model, seed = rawf.stem[4:].rsplit("_seed", 1)
        seed = int(seed)
        prompts, texts = [], []
        for line in rawf.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            p = dict(index[r["pid"]])
            cond = p["condition"] + ("+abstain" if p["abstain"] else "")
            if cond not in conds or p["perturb"] != "none":
                continue
            p["tol_s"] = float(windows[p["event_id"]]["tol_s"])
            prompts.append(p)
            s = r["samples"]
            texts.append(s if isinstance(s, list) else [s])
        if not prompts:
            continue
        n_samples = max(len(t) for t in texts)
        _, clustered = rs.score_samples(prompts, texts, events, windows, model, seed, n_samples)
        det_of = {}
        for p in prompts:
            det_of[(p["event_id"], cs.group_name(p, model, seed))] = p["det"]
        for g, keys in clustered.items():
            per_ev = defaultdict(list)
            cl_rows = []
            for k, items in keys.items():
                it = items[0]
                sc = it["score"]
                if not sc.get("eligible"):
                    continue
                c = it["claim"]
                eid = it["event_id"]
                det = det_of[(eid, g)]
                rows = tables.get(f"{eid}|{det}") or []
                known = list(windows[eid]["df"].columns)
                fa = S.check_a(c, rows)
                fb = S.check_b(c, rows)
                fc = S.check_c(c, known)
                frozen_ok = sc.get("fully_correct") is True
                rec = {"event_id": eid, "type": sc.get("type"), "agreement": float(it.get("agreement", 0.0)),
                       "frozen_ok": frozen_ok, "a": bool(fa), "b": bool(fb), "c": bool(fc),
                       "strict_ok": bool(frozen_ok and fa and fb and fc)}
                per_ev[eid].append(rec)
                cl_rows.append(rec)
            allev = sorted({e for (e, gg) in det_of if gg == g})
            pev = {}
            for e in allev:
                rs_ = per_ev.get(e, [])
                if rs_:
                    pev[e] = {"strict_precision": float(np.mean([r["strict_ok"] for r in rs_])),
                              "frozen_precision": float(np.mean([r["frozen_ok"] for r in rs_])),
                              "a_rate": float(np.mean([r["a"] for r in rs_])), "b_rate": float(np.mean([r["b"] for r in rs_])),
                              "c_rate": float(np.mean([r["c"] for r in rs_])), "n_eligible": len(rs_)}
                else:
                    pev[e] = {"strict_precision": None, "frozen_precision": None, "a_rate": None, "b_rate": None,
                              "c_rate": None, "n_eligible": 0}
            out["groups"][g] = {"n_events": len(allev), "n_samples": n_samples, "per_event": pev,
                                **{m: bootstrap_ci([pev[e][m] for e in allev]) for m in
                                   ("strict_precision", "frozen_precision", "a_rate", "b_rate", "c_rate")}}
            out["claims"][g] = cl_rows
    # seed-average
    seedavg = defaultdict(dict)
    for g, v in out["groups"].items():
        base, s = g.rsplit("|seed", 1)
        seedavg[base][int(s)] = v["per_event"]
    out["seedavg"] = {}
    for base, seeds in seedavg.items():
        allev = sorted(set().union(*[set(v) for v in seeds.values()]))
        agg = {}
        for e in allev:
            agg[e] = {}
            for m in ("strict_precision", "frozen_precision", "a_rate", "b_rate", "c_rate"):
                xs = [seeds[s][e][m] for s in seeds if e in seeds[s] and seeds[s][e][m] is not None]
                agg[e][m] = float(np.mean(xs)) if xs else None
            agg[e]["n_eligible"] = float(np.mean([seeds[s][e]["n_eligible"] for s in seeds if e in seeds[s]]))
        out["seedavg"][base] = {"seeds": sorted(seeds), "n_events": len(allev), "per_event": agg,
                                **{m: bootstrap_ci([agg[e][m] for e in allev]) for m in
                                   ("strict_precision", "frozen_precision", "a_rate", "b_rate", "c_rate")}}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    for base, s in sorted(out["seedavg"].items()):
        f = lambda d: "NA" if d["mean"] is None else f"{d['mean']:.3f}"
        print(base, "n", s["n_events"], "frozen", f(s["frozen_precision"]), "strict", f(s["strict_precision"]),
              "a", f(s["a_rate"]), "b", f(s["b_rate"]), "c", f(s["c_rate"]))


if __name__ == "__main__":
    main()
