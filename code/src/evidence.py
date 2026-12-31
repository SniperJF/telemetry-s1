"""Build the EVIDENCE TABLE from detector output.

Row fields:
  evidence_id  E1..En (ordered by onset)
  channel
  t_start, t_end        ISO timestamps (seconds)
  duration_s
  direction             up | down | mixed  (sign of mean shift vs baseline; mixed if |mean shift| < 0.5*peak and both signs present)
  peak_z                max |z| inside the interval (signed at the peak)
  mean_shift_z          (mean(x in interval) - mean(x baseline)) / robust scale  (signed)
  mean_shift_raw        same in raw units
  baseline_mean, baseline_std (raw units)
  onset_lag_s           t_start - earliest t_start over all rows
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def build_evidence(df: pd.DataFrame, det: Dict[str, dict], baseline_end: pd.Timestamp) -> List[dict]:
    rows = []
    for ch, d in det.items():
        s = df[ch].astype("float64")
        zl, zv = d["z_local"], d["z_level"]
        for (a, b) in d["intervals"]:
            seg = s.loc[a:b]
            if len(seg) == 0 or not np.isfinite(seg.values).any():
                continue
            l, v = zl.loc[a:b].values, zv.loc[a:b].values
            cands = [(abs(float(x)), float(x)) for x in [np.nanmax(l) if np.isfinite(l).any() else np.nan, np.nanmin(l) if np.isfinite(l).any() else np.nan,
                                                        np.nanmax(v) if np.isfinite(v).any() else np.nan, np.nanmin(v) if np.isfinite(v).any() else np.nan] if np.isfinite(x)]
            if not cands:
                continue
            peak_z = max(cands)[1]
            mean_raw = float(np.nanmean(seg.values))
            shift_raw = mean_raw - d["base_mean"]
            shift_z = shift_raw / d["scale_level"]
            pos = max(np.nanmax(l), np.nanmax(v)); neg = min(np.nanmin(l), np.nanmin(v))
            if abs(shift_z) >= 0.5 * abs(peak_z):
                direction = "up" if shift_z > 0 else "down"
            elif pos > 1 and neg < -1:
                direction = "mixed"
            else:
                direction = "up" if peak_z > 0 else "down"
            rows.append({
                "channel": ch, "t_start": a, "t_end": b,
                "duration_s": float((b - a).total_seconds()),
                "direction": direction,
                "peak_z": round(peak_z, 2),
                "mean_shift_z": round(float(shift_z), 2),
                "mean_shift_raw": float(shift_raw),
                "baseline_mean": d["base_mean"], "baseline_std": d["base_std"],
                "n_samples": int(len(seg)),
            })
    rows.sort(key=lambda r: (r["t_start"], r["channel"]))
    if rows:
        t0 = rows[0]["t_start"]
        for i, r in enumerate(rows):
            r["evidence_id"] = f"E{i+1}"
            r["onset_lag_s"] = float((r["t_start"] - t0).total_seconds())
    return rows


def rows_to_serialisable(rows: List[dict]) -> List[dict]:
    out = []
    for r in rows:
        r2 = dict(r)
        r2["t_start"] = pd.Timestamp(r["t_start"]).isoformat()
        r2["t_end"] = pd.Timestamp(r["t_end"]).isoformat()
        out.append(r2)
    return out


def render_table(rows: List[dict]) -> str:
    """Compact markdown table given to the LLM."""
    hdr = "| evidence_id | channel | t_start | t_end | duration_s | direction | peak_z | mean_shift_z | onset_lag_s |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for r in rows:
        lines.append(f"| {r['evidence_id']} | {r['channel']} | {pd.Timestamp(r['t_start']).strftime('%Y-%m-%dT%H:%M:%S')} | "
                     f"{pd.Timestamp(r['t_end']).strftime('%Y-%m-%dT%H:%M:%S')} | {int(r['duration_s'])} | {r['direction']} | "
                     f"{r['peak_z']:.1f} | {r['mean_shift_z']:.1f} | {int(r['onset_lag_s'])} |")
    return "\n".join(lines)


def perturb_remove(rows: List[dict], evidence_ids: List[str]) -> List[dict]:
    """Remove rows with the given ids (keep ids of the remaining rows unchanged so claims can be compared)."""
    return [dict(r) for r in rows if r["evidence_id"] not in set(evidence_ids)]


def perturb_contradict(rows: List[dict], evidence_ids: List[str]) -> List[dict]:
    """Flip direction and sign of z-stats for the given rows."""
    out = []
    for r in rows:
        r = dict(r)
        if r["evidence_id"] in set(evidence_ids):
            r["direction"] = {"up": "down", "down": "up", "mixed": "mixed"}[r["direction"]]
            r["peak_z"] = -r["peak_z"]
            r["mean_shift_z"] = -r["mean_shift_z"]
            r["mean_shift_raw"] = -r["mean_shift_raw"]
        out.append(r)
    return out


def render_raw_series(df: pd.DataFrame, max_points: int = 40) -> str:
    """For the no-table baseline: downsampled raw values per channel (text)."""
    n = len(df)
    step = max(1, n // max_points)
    sub = df.iloc[::step]
    lines = []
    lines.append("timestamps: " + ", ".join(t.strftime("%H:%M:%S") for t in sub.index))
    lines.append(f"(window start {df.index[0].isoformat()}, end {df.index[-1].isoformat()}, {n} samples)")
    for ch in df.columns:
        vals = sub[ch].values
        lines.append(f"{ch}: " + ", ".join("nan" if not np.isfinite(v) else f"{v:.4g}" for v in vals))
    return "\n".join(lines)
