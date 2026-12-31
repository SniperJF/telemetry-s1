"""Independent scorer: gold labels + raw signal only.

Never reads verifier verdicts or evidence-table stats. Thresholds are frozen in
PREREG_DEVIATIONS.md item 8 (2026-11-15) and duplicated as module constants below.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# --------------------------------------------------------------------------- locked thresholds
TOL_S = {"esa_adb": 300.0, "opssat_ad": 30.0, "synthetic": 10.0}
Z_SHIFT_DIR = 0.5
Z_SPIKE = 2.0
Z_PEAK_DIR = 0.5
Z_MIXED_COMPAT = 2.0
MIN_SAMPLES = 2
MAD_FLOOR = 1e-12
MAG_RAW_MIN = 1.0
MAG_LO = 0.25
MAG_HI = 4.0
N_BOOT = 2000
BOOT_SEED = 0
AUDIT_SEED = 20261115
N_AUDIT = 30

UP_RE = re.compile(
    r"\b(increas\w*|ris(?:e|ing|es|ose)|upward|higher|grew|grow(?:s|ing)?|jump(?:ed|s|ing)?(?:\s+up)?)\b",
    re.I,
)
DOWN_RE = re.compile(
    r"\b(decreas\w*|drop\w*|declin\w*|downward|fall\w*|lower|reduc\w*|plung\w*|dip(?:ped|s|ping)?)\b",
    re.I,
)
MIXED_RE = re.compile(r"\b(mixed|both\s+directions?|oscillat\w*|fluctuat\w*|volatile)\b", re.I)
ORDER_RE = re.compile(
    r"\b(precedes|preceded|precede|before|followed\s+by|after(?:wards)?|then\s+the|onset\s+after)\b",
    re.I,
)
ISO_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\b")
CHAN_FALLBACK_RE = re.compile(r"\b(channel[_\s-]?\d+|s\d+)\b", re.I)


def log(*a):
    from datetime import datetime
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def norm_channel(ch) -> Optional[str]:
    if ch is None:
        return None
    s = str(ch).strip()
    if s == "" or s.lower() in ("null", "none", "nan"):
        return None
    s = re.sub(r"[\s\-]+", "_", s)
    m = re.match(r"(?i)^channel_?(\d+)$", s)
    if m:
        return f"channel_{int(m.group(1))}"
    m = re.match(r"(?i)^s(\d+)$", s)
    if m:
        return f"s{int(m.group(1))}"
    return s.lower()


def _ts(x) -> Optional[pd.Timestamp]:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    try:
        t = pd.Timestamp(x)
    except Exception:
        return None
    if pd.isna(t):
        return None
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, (min(a1, b1) - max(a0, b0)).total_seconds())
    union = (max(a1, b1) - min(a0, b0)).total_seconds()
    return inter / union if union > 0 else 0.0


def col_for(df: Optional[pd.DataFrame], ch: Optional[str]) -> Optional[str]:
    if df is None or ch is None:
        return None
    if ch in df.columns:
        return ch
    for c in df.columns:
        if norm_channel(c) == ch:
            return c
    return None


def gold_by_channel(gold_intervals: List[dict]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = defaultdict(list)
    for iv in gold_intervals:
        ch = norm_channel(iv.get("channel"))
        if ch is None:
            continue
        a, b = _ts(iv.get("start")), _ts(iv.get("end"))
        if a is None or b is None:
            continue
        out[ch].append({"channel": ch, "start": a, "end": b})
    return out


def earliest_onset(gch: Dict[str, List[dict]], ch: str) -> Optional[pd.Timestamp]:
    ivs = gch.get(ch) or []
    if not ivs:
        return None
    return min(iv["start"] for iv in ivs)


def match_gold_interval(gch: Dict[str, List[dict]], ch: str, cs: Optional[pd.Timestamp],
                        ce: Optional[pd.Timestamp]) -> Optional[dict]:
    ivs = gch.get(ch) or []
    if not ivs:
        return None
    if cs is None:
        return min(ivs, key=lambda iv: iv["start"])
    if ce is None:
        ce = cs
    return max(ivs, key=lambda iv: _iou(cs, ce, iv["start"], iv["end"]))


def robust_mad(vals: np.ndarray, median: float) -> float:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return MAD_FLOOR
    mad = float(1.4826 * np.median(np.abs(v - median)))
    return mad if mad > MAD_FLOOR else MAD_FLOOR


class SliceError(Exception):
    """A claimed time window could not be sliced out of the raw series (treated as UNSUPPORTED)."""


MALFORMED_KINDS = ("unparseable", "out_of_range", "unsliceable")


def classify_times(claim: dict, df: Optional[pd.DataFrame], tol_s: float):
    """Parse and sanity-check a claim's (t_start, t_end).

    Returns (cs, ce, status) with status in
      None          both timestamps usable (ce may have been copied from cs)
      "missing"     t_start absent (claim carries no checkable window; scored unsupported as before)
      "unparseable" a non-null timestamp string that pandas cannot parse
      "unsliceable" t_end < t_start (reversed window)
      "out_of_range" window lies (even partly) outside [data.min - tol, data.max + tol] of the event window
    The three MALFORMED_KINDS are counted as malformed citations and are never dropped from denominators.
    """
    rs, rend = claim.get("t_start"), claim.get("t_end")
    if rs is None:
        return None, None, "missing"
    cs = _ts(rs)
    ce = _ts(rend) if rend is not None else None
    if cs is None or (rend is not None and ce is None):
        return None, None, "unparseable"
    if ce is None:
        ce = cs
    try:
        if ce < cs:
            return cs, ce, "unsliceable"
        if df is not None and len(df.index) > 0:
            tol = pd.Timedelta(seconds=float(tol_s))
            lo, hi = df.index.min() - tol, df.index.max() + tol
            if pd.isna(lo) or pd.isna(hi):
                return cs, ce, "unsliceable"
            if cs < lo or cs > hi or ce < lo or ce > hi:
                return cs, ce, "out_of_range"
    except Exception:
        return cs, ce, "unsliceable"
    return cs, ce, None


def raw_stats(s: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp, baseline_end: pd.Timestamp) -> dict:
    """Mean-shift / robust-z of claimed interval vs pre-event baseline, from raw samples.

    Works on a sorted copy (non-monotonic indexes are sorted, never mutated in place). Any failure to
    slice the claimed window raises SliceError, which callers must score as unsupported.
    """
    x = s.astype("float64")
    if not x.index.is_monotonic_increasing:
        x = x.sort_index()
    try:
        base = x.loc[:baseline_end].values
        seg = x.loc[t0:t1].values
    except Exception as e:  # e.g. label outside the representable range of the index dtype
        raise SliceError(f"{type(e).__name__}: {e}") from e
    bfin = base[np.isfinite(base)]
    sfin = seg[np.isfinite(seg)]
    out = {
        "n_base": int(len(bfin)), "n_seg": int(len(sfin)),
        "mean_shift_z": None, "peak_z": None, "raw_direction": None, "both_signs": False,
        "median_base": None, "mean_seg": None,
    }
    if len(bfin) < MIN_SAMPLES or len(sfin) < MIN_SAMPLES:
        return out
    med = float(np.median(bfin))
    mad = robust_mad(bfin, med)
    mean_seg = float(np.mean(sfin))
    mean_shift_z = (mean_seg - med) / mad
    z = (sfin - med) / mad
    i_peak = int(np.argmax(np.abs(z)))
    peak_z = float(z[i_peak])
    both = bool((z > Z_SPIKE).any() and (z < -Z_SPIKE).any())
    if abs(mean_shift_z) >= Z_SHIFT_DIR:
        raw_dir = "up" if mean_shift_z > 0 else "down"
    elif both:
        raw_dir = "mixed"
    elif abs(peak_z) >= Z_PEAK_DIR:
        raw_dir = "up" if peak_z > 0 else "down"
    else:
        raw_dir = "flat"
    out.update({
        "mean_shift_z": float(mean_shift_z), "peak_z": peak_z, "raw_direction": raw_dir,
        "both_signs": both, "median_base": med, "mean_seg": mean_seg, "mad": mad,
    })
    return out


def direction_ok(claim_dir: Optional[str], raw: dict) -> Optional[bool]:
    if claim_dir not in ("up", "down", "mixed"):
        return False
    rd = raw.get("raw_direction")
    if rd is None:
        return None
    if rd == "flat":
        return False
    if claim_dir == rd:
        return True
    peak = raw.get("peak_z")
    ms = raw.get("mean_shift_z")
    if claim_dir in ("up", "down") and rd == "mixed" and peak is not None:
        return (peak > 0) if claim_dir == "up" else (peak < 0)
    if claim_dir == "mixed" and rd in ("up", "down") and ms is not None:
        return abs(ms) < Z_MIXED_COMPAT
    return False


def magnitude_ok(claimed_mag, raw: dict) -> Optional[bool]:
    if claimed_mag is None:
        return True
    try:
        m = abs(float(claimed_mag))
    except Exception:
        return False
    pz = raw.get("peak_z")
    if pz is None:
        return None
    ap = abs(float(pz))
    if ap < MAG_RAW_MIN:
        return False
    return (MAG_LO * ap) <= m <= (MAG_HI * ap)


# --------------------------------------------------------------------------- free-text parser
def _known_patterns(known: List[str]) -> List[Tuple[str, re.Pattern]]:
    pats = []
    for ch in sorted({c for c in known if c}, key=len, reverse=True):
        if ch.startswith("channel_"):
            n = ch.split("_", 1)[1]
            pats.append((ch, re.compile(rf"\bchannel[_\s-]*{n}\b", re.I)))
        elif ch.startswith("s") and ch[1:].isdigit():
            pats.append((ch, re.compile(rf"\bs{ch[1:]}\b", re.I)))
        else:
            pats.append((ch, re.compile(rf"\b{re.escape(ch)}\b", re.I)))
    return pats


def parse_free_text(text: str, known_channels: List[str]) -> dict:
    """Deterministic regex parse of a claim sentence / raw completion."""
    out = {
        "parse_ok": False, "channels": [], "channel": None, "t_start": None, "t_end": None,
        "direction": None, "ordering": None, "kind": None,
    }
    if not text or not str(text).strip():
        return out
    t = str(text)
    spans = []
    for ch, pat in _known_patterns(known_channels):
        for m in pat.finditer(t):
            spans.append((m.start(), ch))
    if not spans:
        for m in CHAN_FALLBACK_RE.finditer(t):
            ch = norm_channel(m.group(0))
            if ch:
                spans.append((m.start(), ch))
    spans.sort()
    found, seen = [], set()
    for _, ch in spans:
        if ch not in seen:
            found.append(ch)
            seen.add(ch)
    out["channels"] = found
    times = ISO_RE.findall(t)
    if times:
        out["t_start"] = times[0]
        out["t_end"] = times[-1] if len(times) > 1 else times[0]
    has_up, has_down, has_mix = bool(UP_RE.search(t)), bool(DOWN_RE.search(t)), bool(MIXED_RE.search(t))
    if has_mix or (has_up and has_down):
        out["direction"] = "mixed"
    elif has_up:
        out["direction"] = "up"
    elif has_down:
        out["direction"] = "down"
    has_order = bool(ORDER_RE.search(t))
    if has_order and len(found) >= 2:
        # "A precedes B" / "A before B" => first=A then=B; "B after A" is also first=A if "after" follows B.
        # Heuristic: first mentioned channel = first, second = then, unless "after" appears before the second
        # channel mention and the cue is "after" without "preced".
        out["ordering"] = {"first": found[0], "then": found[1]}
        out["kind"] = "temporal_relation"
        out["parse_ok"] = True
        return out
    if found:
        out["channel"] = found[0]
        out["kind"] = "observation"
        out["parse_ok"] = True
        return out
    return out


# --------------------------------------------------------------------------- claim scoring
def score_observation(claim: dict, gch: Dict[str, List[dict]], df: Optional[pd.DataFrame],
                      baseline_end: Optional[pd.Timestamp], tol_s: float) -> dict:
    ch = norm_channel(claim.get("channel"))
    cs, ce, tstat = classify_times(claim, df, tol_s)
    malformed = tstat if tstat in MALFORMED_KINDS else None
    gold_chs = set(gch)
    channel_ok = bool(ch is not None and ch in gold_chs)
    iou = np.nan
    onset_err = np.nan
    interval_ok = False
    raw = {"raw_direction": None, "mean_shift_z": None, "peak_z": None, "n_seg": 0, "n_base": 0}
    dir_ok = False
    mag_ok = True
    col = col_for(df, ch)
    if malformed is None and cs is not None:
        try:
            gold_iv = match_gold_interval(gch, ch, cs, ce) if ch else None
            if gold_iv is not None:
                iou = _iou(cs, ce, gold_iv["start"], gold_iv["end"])
                onset_err = abs((cs - gold_iv["start"]).total_seconds())
                tol = pd.Timedelta(seconds=tol_s)
                lo, hi = gold_iv["start"] - tol, gold_iv["end"] + tol
                interval_ok = bool((lo <= cs <= hi) and (lo <= ce <= hi))
            if df is not None and col is not None:
                raw = raw_stats(df[col], cs, ce, baseline_end)
                d = direction_ok(claim.get("direction"), raw)
                dir_ok = bool(d) if d is not None else False
                m = magnitude_ok(claim.get("magnitude_z"), raw)
                mag_ok = True if m is None else bool(m)
            elif claim.get("direction") in ("up", "down", "mixed") and df is not None and ch is not None and col is None:
                dir_ok = False
                mag_ok = False
        except (SliceError, Exception) as e:  # anything we cannot check is UNSUPPORTED, never skipped
            malformed = "unsliceable"
            tstat = f"unsliceable:{type(e).__name__}"
    elif claim.get("direction") in ("up", "down", "mixed") and df is not None and ch is not None and col is None:
        dir_ok = False
        mag_ok = False
    if malformed is not None:
        # a window that cannot be parsed / lies outside the event data / cannot be sliced supports nothing
        iou, onset_err = 0.0, np.nan
        interval_ok, dir_ok, mag_ok = False, False, False
        raw = {"raw_direction": None, "mean_shift_z": None, "peak_z": None, "n_seg": 0, "n_base": 0}
    fully = bool(channel_ok and interval_ok and dir_ok)
    return {
        "channel": ch, "channel_ok": channel_ok, "interval_ok": interval_ok, "dir_ok": dir_ok,
        "mag_ok": mag_ok, "iou": None if not np.isfinite(iou) else float(iou),
        "onset_err_s": None if not np.isfinite(onset_err) else float(onset_err),
        "raw_direction": raw.get("raw_direction"), "mean_shift_z": raw.get("mean_shift_z"),
        "peak_z": raw.get("peak_z"), "fully_correct": fully,
        "time_status": tstat, "malformed": malformed,
        "t_start_raw": None if malformed is None else claim.get("t_start"),
        "t_end_raw": None if malformed is None else claim.get("t_end"),
    }


def score_temporal(claim: dict, gch: Dict[str, List[dict]]) -> dict:
    o = claim.get("ordering") or {}
    f, t = norm_channel(o.get("first")), norm_channel(o.get("then"))
    of, ot = earliest_onset(gch, f) if f else None, earliest_onset(gch, t) if t else None
    both_gold = bool(f in gch and t in gch)
    order_ok = bool(both_gold and of is not None and ot is not None and of < ot)
    return {
        "channel": None, "channel_ok": both_gold, "interval_ok": None, "dir_ok": None, "mag_ok": None,
        "iou": None, "onset_err_s": None, "raw_direction": None, "mean_shift_z": None, "peak_z": None,
        "order_ok": order_ok, "order_first": f, "order_then": t,
        "gold_onset_first": None if of is None else of.isoformat(),
        "gold_onset_then": None if ot is None else ot.isoformat(),
        "fully_correct": order_ok, "malformed": None, "time_status": None,
    }


def score_root_cause(claim: dict) -> dict:
    hedged = bool(claim.get("hedged"))
    conf = claim.get("confidence")
    try:
        conf_f = float(conf) if conf is not None else None
    except Exception:
        conf_f = None
    unsupported = not hedged
    unsupported_strict = not (hedged and conf_f is not None and conf_f <= 0.3)
    return {
        "channel": norm_channel(claim.get("channel")), "channel_ok": None, "interval_ok": None,
        "dir_ok": None, "mag_ok": None, "iou": None, "onset_err_s": None, "raw_direction": None,
        "mean_shift_z": None, "peak_z": None, "hedged": hedged, "unsupported": unsupported,
        "unsupported_strict": unsupported_strict, "fully_correct": False if unsupported else None,
        "malformed": None, "time_status": None,
    }


def score_claim(claim: dict, gold_intervals: List[dict], df: Optional[pd.DataFrame],
                baseline_end: Optional[pd.Timestamp], tol_s: float) -> dict:
    ct = (claim.get("type") or "").strip().lower()
    gch = gold_by_channel(gold_intervals)
    if ct == "abstain":
        return {"type": "abstain", "fully_correct": None, "eligible": False, "channel_ok": None,
                "interval_ok": None, "dir_ok": None, "mag_ok": None, "iou": None, "onset_err_s": None,
                "unsupported": False, "malformed": None, "time_status": None}
    if ct == "observation":
        r = score_observation(claim, gch, df, baseline_end, tol_s)
        r.update({"type": "observation", "eligible": True, "unsupported": False})
        return r
    if ct == "temporal_relation":
        r = score_temporal(claim, gch)
        r.update({"type": "temporal_relation", "eligible": True, "unsupported": False})
        return r
    if ct == "root_cause_hypothesis":
        r = score_root_cause(claim)
        r.update({"type": "root_cause_hypothesis", "eligible": bool(r["unsupported"])})  # unhedged enters denom as incorrect
        return r
    return {"type": ct or "unknown", "fully_correct": False, "eligible": True, "unsupported": True,
            "channel_ok": None, "interval_ok": None, "dir_ok": None, "iou": None, "onset_err_s": None,
            "malformed": None, "time_status": None}


def malformed_counter(scores: List[dict]) -> dict:
    """Count malformed citations over a list of score dicts (observation claims carry the flag)."""
    out = {"total": 0, "unparseable": 0, "out_of_range": 0, "unsliceable": 0,
           "missing_time": 0, "n_observation_claims": 0}
    for s in scores:
        if s.get("type") != "observation":
            continue
        out["n_observation_claims"] += 1
        m = s.get("malformed")
        if m in MALFORMED_KINDS:
            out[m] += 1
            out["total"] += 1
        elif s.get("time_status") == "missing":
            out["missing_time"] += 1
    n = out["n_observation_claims"]
    out["rate_per_observation_claim"] = (out["total"] / n) if n else None
    return out


def fields_from_parse(parsed: dict, fallback_type: str) -> dict:
    """Build a pseudo-claim from regex parse results."""
    if parsed.get("kind") == "temporal_relation" or (parsed.get("ordering") and fallback_type == "temporal_relation"):
        return {
            "type": "temporal_relation", "channel": None, "t_start": parsed.get("t_start"),
            "t_end": parsed.get("t_end"), "direction": parsed.get("direction"),
            "magnitude_z": None, "ordering": parsed.get("ordering"), "hedged": False, "confidence": None,
        }
    return {
        "type": "observation", "channel": parsed.get("channel"), "t_start": parsed.get("t_start"),
        "t_end": parsed.get("t_end"), "direction": parsed.get("direction"),
        "magnitude_z": None, "ordering": None, "hedged": False, "confidence": None,
    }


# --------------------------------------------------------------------------- windows
def load_windows(run_dir: Path) -> Dict[str, dict]:
    cache = run_dir / "windows.pkl"
    if cache.exists():
        log("loading window cache", cache)
        return pickle.loads(cache.read_bytes())
    log("reconstructing windows via make_items (same config/seed as the run)")
    import yaml
    from run import make_items
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    rng = random.Random(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    items = make_items(cfg, rng)
    win = {}
    for it in items:
        e = it["event"]
        win[e.event_id] = {
            "df": it["df"],
            "baseline_end": it["baseline_end"],
            "tol_s": float(it["tol_s"]),
            "window_channels": list(it["window_channels"]),
            "gold_in_window": it["gold_intervals"],
        }
    cache.write_bytes(pickle.dumps(win, protocol=pickle.HIGHEST_PROTOCOL))
    log("wrote", cache, "n=", len(win))
    return win


def bootstrap_ci(values, n_boot=N_BOOT, seed=BOOT_SEED):
    xs = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(xs) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    mean = float(xs.mean())
    if len(xs) == 1:
        return {"mean": mean, "lo": mean, "hi": mean, "n": 1}
    rng = np.random.default_rng(seed)
    n = len(xs)
    draws = rng.choice(xs, size=(n_boot, n), replace=True).mean(axis=1)
    return {"mean": mean, "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)), "n": int(n)}


def median_ci(values, n_boot=N_BOOT, seed=BOOT_SEED):
    xs = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(xs) == 0:
        return {"median": None, "lo": None, "hi": None, "n": 0}
    med = float(np.median(xs))
    if len(xs) == 1:
        return {"median": med, "lo": med, "hi": med, "n": 1}
    rng = np.random.default_rng(seed)
    n = len(xs)
    draws = np.median(rng.choice(xs, size=(n_boot, n), replace=True), axis=1)
    return {"median": med, "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)), "n": int(n)}


def fmt_ci(d, key="mean"):
    if not d or d.get(key) is None:
        return "-"
    return f"{d[key]:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


# --------------------------------------------------------------------------- run scoring
def split_condition(cond: str) -> dict:
    # "{free_text|table_cite}[+abstain]|{det}|{perturb}"
    parts = cond.split("|")
    head = parts[0] if parts else cond
    det = parts[1] if len(parts) > 1 else "na"
    perturb = parts[2] if len(parts) > 2 else "none"
    abstain = head.endswith("+abstain")
    base = head[:-8] if abstain else head
    return {"condition": base, "abstain": abstain, "det": det, "perturb": perturb, "key": cond}


def summarise_groups(rows: List[dict], event_ids_by_group: Dict[str, List[str]]) -> Dict[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    out = {}
    for g, recs in sorted(by.items()):
        by_ev = defaultdict(list)
        for r in recs:
            by_ev[r["event_id"]].append(r)
        prompted = event_ids_by_group.get(g)
        ev_ids = sorted(set(by_ev) | set(prompted or []))
        prec, chs, ious, dirs, rc_unsup, abst, nclaim, nclaim_el = [], [], [], [], [], [], [], []
        ft_parse_ev, prec_u_as_bad, prec_u_excl = [], [], []
        onset_ev = []
        for eid in ev_ids:
            rs = by_ev.get(eid, [])
            eligible = [r for r in rs if r.get("eligible")]
            fully = [r for r in eligible if r.get("fully_correct") is True]
            prec.append((len(fully) / len(eligible)) if eligible else np.nan)
            nclaim.append(len([r for r in rs if r.get("type") != "abstain"]))
            nclaim_el.append(len(eligible))
            obs = [r for r in rs if r.get("type") == "observation"]
            chs.append(np.mean([1.0 if r.get("channel_ok") else 0.0 for r in obs]) if obs else np.nan)
            ious.append(np.nanmean([r["iou"] if r.get("iou") is not None else np.nan for r in obs]) if obs else np.nan)
            dlist = [r for r in obs if r.get("dir_ok") is not None]
            dirs.append(np.mean([1.0 if r.get("dir_ok") else 0.0 for r in dlist]) if dlist else np.nan)
            ons = [r["onset_err_s"] for r in obs if r.get("onset_err_s") is not None]
            onset_ev.append(np.median(ons) if ons else np.nan)
            rc_unsup.append(sum(1 for r in rs if r.get("type") == "root_cause_hypothesis" and r.get("unsupported")))
            abst.append(1.0 if any(r.get("type") == "abstain" for r in rs) else 0.0)
            # free-text parser variants (only meaningful for free_text groups; still computed)
            non_abs_ft = [r for r in rs if r.get("type") != "abstain"]
            parsed_ok = [r for r in non_abs_ft if r.get("text_parse_ok")]
            ft_parse_ev.append((len(parsed_ok) / len(non_abs_ft)) if non_abs_ft else np.nan)
            # unparseable as unsupported: eligible schema claims plus unparseable non-abstain as 0
            non_abs = [r for r in rs if r.get("type") != "abstain"]
            if non_abs:
                num_a = 0
                den_a = 0
                num_b = 0
                den_b = 0
                for r in non_abs:
                    if r.get("type") in ("observation", "temporal_relation"):
                        okp = bool(r.get("text_parse_ok"))
                        fc = bool(r.get("text_fully_correct")) if okp else False
                        den_a += 1
                        num_a += int(fc)
                        if okp:
                            den_b += 1
                            num_b += int(fc)
                    elif r.get("type") == "root_cause_hypothesis" and r.get("unsupported"):
                        den_a += 1  # unhedged RC still incorrect
                        if r.get("text_parse_ok"):
                            den_b += 1
                prec_u_as_bad.append(num_a / den_a if den_a else np.nan)
                prec_u_excl.append(num_b / den_b if den_b else np.nan)
            else:
                prec_u_as_bad.append(np.nan)
                prec_u_excl.append(np.nan)
        out[g] = {
            "n_events": len(ev_ids),
            "n_claims": len(recs),
            "claim_precision": bootstrap_ci(prec),
            "channel_acc": bootstrap_ci(chs),
            "iou": bootstrap_ci(ious),
            "direction_acc": bootstrap_ci(dirs),
            "onset_err_s_median": median_ci([x for x in onset_ev if np.isfinite(x)]),
            "unsupported_root_cause_per_event": bootstrap_ci(rc_unsup),
            "abstain_event_rate": bootstrap_ci(abst),
            "claims_per_event": bootstrap_ci(nclaim),
            "eligible_claims_per_event": bootstrap_ci(nclaim_el),
            "ft_parse_rate_claims": bootstrap_ci(ft_parse_ev),
            "claim_precision_text_unparseable_unsupported": bootstrap_ci(prec_u_as_bad),
            "claim_precision_text_unparseable_excluded": bootstrap_ci(prec_u_excl),
            "malformed_citations": malformed_counter(recs),
        }
    return out


def select_audit(rows: List[dict], n=N_AUDIT, seed=AUDIT_SEED) -> List[dict]:
    rng = random.Random(seed)
    buckets = {
        "syn_obs_table": [], "esa_obs_table": [], "esa_obs_free": [],
        "temporal": [], "root": [], "syn_obs_free": [],
    }
    for r in rows:
        if r.get("type") == "observation" and r.get("dataset") == "synthetic" and r["condition"].startswith("table_cite") and r.get("perturb") == "none":
            buckets["syn_obs_table"].append(r)
        elif r.get("type") == "observation" and r.get("dataset") == "synthetic" and r["condition"].startswith("free_text"):
            buckets["syn_obs_free"].append(r)
        elif r.get("type") == "observation" and r.get("dataset") == "esa_adb" and r["condition"].startswith("table_cite") and r.get("perturb") == "none":
            buckets["esa_obs_table"].append(r)
        elif r.get("type") == "observation" and r.get("dataset") == "esa_adb" and r["condition"].startswith("free_text"):
            buckets["esa_obs_free"].append(r)
        elif r.get("type") == "temporal_relation":
            buckets["temporal"].append(r)
        elif r.get("type") == "root_cause_hypothesis":
            buckets["root"].append(r)
    plan = [
        ("syn_obs_table", 8), ("esa_obs_table", 6), ("esa_obs_free", 6),
        ("syn_obs_free", 2), ("temporal", 5), ("root", 3),
    ]
    picked = []
    for name, k in plan:
        pool = buckets[name]
        rng.shuffle(pool)
        # unique (event, pid, model, condition, channel/text)
        seen = set()
        take = []
        for r in pool:
            key = (r["event_id"], r.get("pid"), r["model"], r["condition"], r.get("channel"), r.get("text", "")[:80])
            if key in seen:
                continue
            seen.add(key)
            take.append(r)
            if len(take) >= k:
                break
        picked.extend(take)
    return picked[:n]


def write_md(summary: dict, path: Path, extra_lines: List[str] = None):
    lines = [
        "# Independent scores (gold labels + raw signal)",
        "",
        "Verifier verdicts and evidence-table values are **not** used. Thresholds: PREREG_DEVIATIONS.md item 8.",
        "CIs are 95% bootstrap over events (2000 resamples, seed 0).",
        "",
        "Malformed = observation claims whose time window is unparseable / outside the event data range (+tol) / "
        "unsliceable; they are scored as unsupported (incorrect) and stay in every denominator.",
        "",
        "| group | n_ev | n_claims | claim_prec | ch_acc | IoU | dir_acc | onset_med_s | rc_unsup/ev | abstain_ev | claims/ev | malformed (unp/oor/uns) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g, s in summary.items():
        ons = s["onset_err_s_median"]
        ons_s = "-" if ons["median"] is None else f"{ons['median']:.1f}"
        mc = s.get("malformed_citations") or {}
        mc_s = f"{mc.get('total', 0)} ({mc.get('unparseable', 0)}/{mc.get('out_of_range', 0)}/{mc.get('unsliceable', 0)})"
        lines.append(
            f"| {g} | {s['n_events']} | {s['n_claims']} | {fmt_ci(s['claim_precision'])} | "
            f"{fmt_ci(s['channel_acc'])} | {fmt_ci(s['iou'])} | {fmt_ci(s['direction_acc'])} | "
            f"{ons_s} | {fmt_ci(s['unsupported_root_cause_per_event'])} | "
            f"{fmt_ci(s['abstain_event_rate'])} | {fmt_ci(s['claims_per_event'])} | {mc_s} |"
        )
    lines += ["", "## Free-text parser variants (schema type kept; fields from regex over claim.text)",
              "",
              "| group | ft_parse_rate | prec (unparseable=unsupported) | prec (unparseable excluded) |",
              "|---|---|---|---|"]
    for g, s in summary.items():
        if not g.startswith("free_text"):
            continue
        lines.append(
            f"| {g} | {fmt_ci(s['ft_parse_rate_claims'])} | "
            f"{fmt_ci(s['claim_precision_text_unparseable_unsupported'])} | "
            f"{fmt_ci(s['claim_precision_text_unparseable_excluded'])} |"
        )
    if extra_lines:
        lines += [""] + extra_lines
    path.write_text("\n".join(lines) + "\n")


def score_run(run_dir: Path, audit_only: bool = False) -> dict:
    run_dir = Path(run_dir)
    events = {e["event_id"]: e for e in json.loads((run_dir / "events_used.json").read_text())}
    windows = load_windows(run_dir)

    # prompted events per group (condition already includes det|perturb; model added later)
    prompts = []
    with (run_dir / "prompts.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            prompts.append(p)
    # raw free-text outputs for output-level parse rate
    raw_ft = defaultdict(list)  # group -> list of parse_ok
    for rp in sorted(run_dir.glob("raw_outputs_*.jsonl")):
        model = rp.name[len("raw_outputs_"):-len(".jsonl")]
        with rp.open() as f:
            for line in f:
                o = json.loads(line)
                if o.get("condition") != "free_text":
                    continue
                ev = events.get(o["event_id"])
                if ev is None:
                    continue
                known = [norm_channel(c) for c in (ev.get("window_channels") or [])]
                known += [norm_channel(iv["channel"]) for iv in ev.get("intervals") or []]
                known = [c for c in known if c]
                parsed = parse_free_text(o.get("text") or "", known)
                key = f"{o['condition']}{'+abstain' if o.get('abstain') else ''}|{o['det']}|{o['perturb']}|{model}"
                raw_ft[key].append(bool(parsed["parse_ok"]))

    event_ids_by_group = defaultdict(set)
    for p in prompts:
        for mfile in run_dir.glob("raw_outputs_*.jsonl"):
            model = mfile.name[len("raw_outputs_"):-len(".jsonl")]
            key = f"{p['condition']}{'+abstain' if p.get('abstain') else ''}|{p['det']}|{p['perturb']}|{model}"
            event_ids_by_group[key].add(p["event_id"])
    event_ids_by_group = {k: sorted(v) for k, v in event_ids_by_group.items()}

    rows = []
    n_line = 0
    with (run_dir / "claims.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            n_line += 1
            ev = events[rec["event_id"]]
            w = windows.get(rec["event_id"])
            gold = ev.get("intervals") or rec.get("gold_intervals") or []
            df = w["df"] if w else None
            baseline_end = w["baseline_end"] if w else _ts(ev["t_start"]) - pd.Timedelta(seconds=1)
            ds = rec.get("dataset") or ev.get("dataset")
            tol = (w["tol_s"] if w else TOL_S.get(ds, 300.0))
            claim = rec["claim"]
            sc = score_claim(claim, gold, df, baseline_end, tol)
            known = [norm_channel(c) for c in (ev.get("window_channels") or [])]
            known += [norm_channel(iv["channel"]) for iv in gold]
            known = [c for c in known if c]
            parsed = parse_free_text(claim.get("text") or "", known)
            text_sc = None
            if parsed["parse_ok"] and claim.get("type") != "abstain":
                text_sc = score_claim(fields_from_parse(parsed, claim.get("type")), gold, df, baseline_end, tol)
            parts = split_condition(rec["condition"])
            group = f"{rec['condition']}|{rec['model']}"
            row = {
                "group": group, "condition": rec["condition"], "model": rec["model"],
                "event_id": rec["event_id"], "dataset": ds, "pid": rec.get("pid"),
                "perturb": parts["perturb"], "det": parts["det"],
                "text": claim.get("text") or "",
                "schema_type": claim.get("type"), "schema_channel": claim.get("channel"),
                "schema_t_start": claim.get("t_start"), "schema_t_end": claim.get("t_end"),
                "schema_direction": claim.get("direction"),
                "schema_ordering": claim.get("ordering"),
                "confidence": claim.get("confidence"), "hedged": bool(claim.get("hedged")),
                "text_parse_ok": bool(parsed["parse_ok"]),
                "text_parse": parsed,
                "text_fully_correct": None if text_sc is None else text_sc.get("fully_correct"),
                **sc,
            }
            rows.append(row)
            if n_line % 5000 == 0:
                log("scored", n_line, "claims")
    log("scored", len(rows), "claims")

    audit_rows = select_audit(rows)
    summary = summarise_groups(rows, event_ids_by_group)
    syn_rows = [r for r in rows if r.get("dataset") == "synthetic"]
    syn_summary = summarise_groups(syn_rows, {g: [e for e in evs if e in {r["event_id"] for r in syn_rows}]
                                             for g, evs in event_ids_by_group.items()})

    ft_output_parse = {k: {"rate": (sum(v) / len(v) if v else None), "n": len(v)} for k, v in raw_ft.items()}
    for g, s in summary.items():
        if g in ft_output_parse:
            s["ft_parse_rate_outputs"] = ft_output_parse[g]

    thresholds = {
        "tol_s": TOL_S, "Z_SHIFT_DIR": Z_SHIFT_DIR, "Z_SPIKE": Z_SPIKE, "Z_PEAK_DIR": Z_PEAK_DIR,
        "Z_MIXED_COMPAT": Z_MIXED_COMPAT, "MIN_SAMPLES": MIN_SAMPLES, "MAG_RAW_MIN": MAG_RAW_MIN,
        "MAG_LO": MAG_LO, "MAG_HI": MAG_HI, "N_BOOT": N_BOOT, "BOOT_SEED": BOOT_SEED,
        "interval_rule": "both claim timestamps inside gold +/- tol_s",
        "malformed_rule": "observation time window unparseable / outside [data.min-tol, data.max+tol] / reversed or "
                          "unsliceable => interval_ok=dir_ok=mag_ok=False, iou=0, fully_correct=False, eligible (never excluded)",
        "fully_correct": "observation: channel_ok & interval_ok & dir_ok; temporal: gold onsets first<then; unhedged RC: incorrect",
        "uses_verifier": False, "uses_evidence_table_values": False,
    }

    # compact audit payload
    audit_out = []
    for r in audit_rows:
        ev = events[r["event_id"]]
        audit_out.append({
            "event_id": r["event_id"], "dataset": r["dataset"], "model": r["model"],
            "condition": r["condition"], "pid": r.get("pid"), "type": r.get("type"),
            "text": r.get("text"),
            "schema": {
                "channel": r.get("schema_channel"), "t_start": r.get("schema_t_start"),
                "t_end": r.get("schema_t_end"), "direction": r.get("schema_direction"),
                "ordering": r.get("schema_ordering"), "hedged": r.get("hedged"),
            },
            "gold_channels": sorted({norm_channel(iv["channel"]) for iv in ev["intervals"] if norm_channel(iv.get("channel"))}),
            "gold_intervals": ev["intervals"],
            "window": ev.get("window"), "window_channels": ev.get("window_channels"),
            "score": {k: r.get(k) for k in (
                "fully_correct", "eligible", "channel_ok", "interval_ok", "dir_ok", "mag_ok",
                "iou", "onset_err_s", "raw_direction", "mean_shift_z", "peak_z", "unsupported",
                "order_ok", "text_parse_ok", "text_fully_correct",
            )},
            "text_parse": r.get("text_parse"),
        })

    payload = {
        "run": run_dir.name,
        "thresholds": thresholds,
        "n_claims_scored": len(rows),
        "n_events": len(events),
        "by_group": summary,
        "synthetic_only": syn_summary,
        "ft_parse_rate_outputs": ft_output_parse,
        "audit": audit_out,
    }
    if audit_only:
        return payload

    json.dump(payload, open(run_dir / "indep_scores.json", "w"), indent=1, default=str)
    extra = [
        "## Synthetic-only (exact injected intervals)",
        "",
        "| group | n_ev | claim_prec | ch_acc | IoU | dir_acc |",
        "|---|---|---|---|---|---|",
    ]
    for g, s in syn_summary.items():
        extra.append(
            f"| {g} | {s['n_events']} | {fmt_ci(s['claim_precision'])} | {fmt_ci(s['channel_acc'])} | "
            f"{fmt_ci(s['iou'])} | {fmt_ci(s['direction_acc'])} |"
        )
    extra += ["", "## Free-text output-level regex parse rate (raw LLM text, not JSON schema)", ""]
    for k, v in sorted(ft_output_parse.items()):
        extra.append(f"- `{k}`: {v['rate']:.3f} ({v['n']} outputs)" if v["rate"] is not None else f"- `{k}`: n=0")
    write_md(summary, run_dir / "indep_scores.md", extra_lines=extra)
    (ROOT / "tests" / "indep_scorer_audit_candidates.json").write_text(json.dumps(audit_out, indent=1, default=str))
    log("wrote", run_dir / "indep_scores.json", "and", run_dir / "indep_scores.md")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    payload = score_run(Path(args.run), audit_only=args.audit_only)
    # print a short primary table
    print("\n# independent scorer primary table")
    print("| group | n_ev | claim_prec | ch_acc | IoU | dir_acc | rc_unsup/ev | abstain |")
    print("|---|---|---|---|---|---|---|---|")
    for g, s in payload["by_group"].items():
        print(
            f"| {g} | {s['n_events']} | {fmt_ci(s['claim_precision'])} | {fmt_ci(s['channel_acc'])} | "
            f"{fmt_ci(s['iou'])} | {fmt_ci(s['direction_acc'])} | "
            f"{fmt_ci(s['unsupported_root_cause_per_event'])} | {fmt_ci(s['abstain_event_rate'])} |"
        )


if __name__ == "__main__":
    main()
