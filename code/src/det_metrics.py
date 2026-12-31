"""Detector-level interval metrics vs gold (shared by ndt_tune.py, sensitivity.py, detector_eval_split.py).

Interval matching = eval_detectors.pr_for (a detected interval is a TP if it overlaps a gold interval of the same channel
with > 0 s overlap; a gold interval is recalled if some detected interval of the same channel overlaps it).
micro precision = TP detected intervals / all detected intervals (pooled over windows);
micro recall = recalled gold intervals / all gold intervals; F1 = 2PR/(P+R); event recall = share of windows where >= 1
gold interval is recalled. Gold = window gold (gold_in_window, the intervals the oracle detector shows).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _overlap(a0, a1, b0, b1) -> bool:
    return (min(a1, b1) - max(a0, b0)).total_seconds() > 0


def ivs_from_det(d: dict):
    out = []
    for ch, info in d.items():
        for a, b in info.get("intervals") or []:
            out.append((ch, pd.Timestamp(a), pd.Timestamp(b)))
    return out


def window_counts(gold, det_ivs):
    tp_g = sum(1 for ch, a, b in gold if any(c == ch and _overlap(a, b, x, y) for c, x, y in det_ivs))
    tp_d = sum(1 for ch, a, b in det_ivs if any(c == ch and _overlap(a, b, x, y) for c, x, y in gold))
    return {"n_gold": len(gold), "tp_gold": tp_g, "n_det": len(det_ivs), "tp_det": tp_d, "event_hit": int(tp_g > 0)}


def gold_of(w):
    return [(iv["channel"], pd.Timestamp(iv["start"]), pd.Timestamp(iv["end"])) for iv in (w.get("gold_in_window") or [])]


def aggregate(counts):
    ng = sum(c["n_gold"] for c in counts); tg = sum(c["tp_gold"] for c in counts)
    nd = sum(c["n_det"] for c in counts); td = sum(c["tp_det"] for c in counts)
    P = td / nd if nd else float("nan"); R = tg / ng if ng else float("nan")
    F1 = 2 * P * R / (P + R) if nd and ng and (P + R) > 0 else 0.0
    return {"precision": P, "recall": R, "f1": F1, "event_recall": float(np.mean([c["event_hit"] for c in counts])) if counts else float("nan"),
            "n_windows": len(counts), "n_gold": ng, "n_det": nd, "mean_det_per_window": nd / len(counts) if counts else float("nan"),
            "windows_with_rows": sum(1 for c in counts if c["n_det"] > 0)}
