"""Anomaly detectors producing per-channel intervals plus the deviation traces used for evidence stats.

Two robust deviation traces per channel (both in "robust sigma" units of the pre-event BASELINE):
  z_local : (x - rolling_median_W(x)) / (1.4826 * MAD_baseline(x - rolling_median_W(x)))   -> spikes / fast excursions
  z_level : (rolling_mean_S(x) - median_baseline(x)) / (1.4826 * MAD_baseline(x))          -> level shifts / drifts
robust_z detector: flag where |z_local| > thr OR |z_level| > thr, only after the baseline; merge flags closer than
`merge_gap` samples; drop intervals shorter than `min_len` samples; keep at most `max_intervals_per_channel` strongest.
oracle detector: returns the gold label intervals (per channel) and the same traces for stats.
Return format: {channel: {"z_local": Series, "z_level": Series, "scale_local": float, "scale_level": float,
                          "base_mean": float, "base_median": float, "base_std": float, "intervals": [(t0, t1), ...]}}
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _mad(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)))


def _safe_scale(primary: float, fallbacks: List[float], floor: float = 1e-9) -> float:
    for v in [primary] + fallbacks:
        if v is not None and np.isfinite(v) and v > floor:
            return float(v)
    return floor


def traces(s: pd.Series, baseline_end: pd.Timestamp, window: int = 31, smooth: int = 5) -> dict:
    x = s.astype("float64")
    base = x.loc[:baseline_end]
    bvals = base.values[np.isfinite(base.values)]
    base_mean = float(np.mean(bvals)) if len(bvals) else float("nan")
    base_median = float(np.median(bvals)) if len(bvals) else float("nan")
    base_std = float(np.std(bvals)) if len(bvals) else float("nan")
    # local
    med = x.rolling(window, center=True, min_periods=max(3, window // 4)).median()
    resid = x - med
    scale_local = _safe_scale(_mad(resid.loc[:baseline_end].values), [np.nanstd(resid.loc[:baseline_end].values), _mad(bvals), base_std, abs(base_mean) * 1e-3])
    z_local = resid / scale_local
    # level
    sm = x.rolling(smooth, center=True, min_periods=1).mean()
    scale_level = _safe_scale(_mad(bvals), [base_std, scale_local, abs(base_mean) * 1e-3])
    z_level = (sm - base_median) / scale_level
    return {"z_local": z_local, "z_level": z_level, "scale_local": scale_local, "scale_level": scale_level,
            "base_mean": base_mean, "base_median": base_median, "base_std": base_std}


def _flags_to_intervals(flag: np.ndarray, index: pd.DatetimeIndex, merge_gap: int, min_len: int):
    out = []
    n = len(flag)
    i = 0
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] - 1 <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(index[a], index[b]) for a, b in merged if b - a + 1 >= min_len]


def robust_z_detect(df: pd.DataFrame, baseline_end: pd.Timestamp, thr: float = 5.0, window: int = 31, smooth: int = 5,
                    merge_gap: int = 10, min_len: int = 2, max_intervals_per_channel: int = 3) -> Dict[str, dict]:
    res = {}
    for ch in df.columns:
        s = df[ch]
        if s.notna().sum() < 10 or s.loc[:baseline_end].notna().sum() < 5:
            continue
        tr = traces(s, baseline_end, window=window, smooth=smooth)
        zl, zv = tr["z_local"].values, tr["z_level"].values
        flag = ((np.abs(zl) > thr) & np.isfinite(zl)) | ((np.abs(zv) > thr) & np.isfinite(zv))
        flag &= np.asarray(tr["z_local"].index > baseline_end)
        ivs = _flags_to_intervals(flag, tr["z_local"].index, merge_gap, min_len)
        if len(ivs) > max_intervals_per_channel:
            def strength(ab):
                a, b = ab
                return -max(np.nanmax(np.abs(tr["z_local"].loc[a:b].values)), np.nanmax(np.abs(tr["z_level"].loc[a:b].values)))
            ivs = sorted(sorted(ivs, key=strength)[:max_intervals_per_channel])
        if ivs:
            res[ch] = {**tr, "intervals": ivs}
    return res


def oracle_detect(df: pd.DataFrame, baseline_end: pd.Timestamp, gold_intervals: List[dict], window: int = 31, smooth: int = 5) -> Dict[str, dict]:
    res = {}
    for ch in df.columns:
        s = df[ch]
        if s.notna().sum() < 10 or s.loc[:baseline_end].notna().sum() < 5:
            continue
        ivs = []
        for iv in gold_intervals:
            if iv["channel"] != ch:
                continue
            a, b = pd.Timestamp(iv["start"]), pd.Timestamp(iv["end"])
            a = max(a, df.index[0]); b = min(b, df.index[-1])
            if a <= b:
                ivs.append((a, b))
        if ivs:
            res[ch] = {**traces(s, baseline_end, window=window, smooth=smooth), "intervals": sorted(ivs)}
    return res
