"""Metrics for claim quality.

Per claim we have: condition, event, verifier decision (ok/reasons), model confidence, gold event intervals.
Metrics:
  parse_rate                 fraction of LLM outputs that parse into >=1 claim
  claim_error_rate           fraction of non-abstain claims rejected by the verifier
  risk_coverage              risk (error rate among selected) vs coverage (fraction selected) sweeping a confidence threshold;
                             also the single point "verifier-pass selection"
  channel_acc                observation claims whose channel is in the gold channel set of the event
  onset_err_s / iou          observation claims with times: |claim.t_start - gold onset of that channel|; IoU of claim window vs gold interval
  root_cause_unsupported_rate fraction of claims that are unhedged root-cause assertions
  abstain_rate               fraction of events with >=1 abstain claim
  random_channel_acc         expected accuracy of a uniformly random channel from the window's channel set
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, (min(a1, b1) - max(a0, b0)).total_seconds())
    union = (max(a1, b1) - min(a0, b0)).total_seconds()
    return inter / union if union > 0 else 0.0


def claim_level_table(records: List[dict]) -> pd.DataFrame:
    """records: one per claim with keys: condition, model, event_id, claim, verdict, gold_intervals, window_channels."""
    rows = []
    for r in records:
        c, v = r["claim"], r["verdict"]
        gold = r["gold_intervals"]
        gold_ch = {g["channel"] for g in gold}
        ch = c.get("channel")
        ch_ok = (ch in gold_ch) if (c["type"] == "observation" and ch) else np.nan
        onset_err, iou = np.nan, np.nan
        if c["type"] == "observation" and ch in gold_ch and c.get("t_start"):
            try:
                cs = pd.Timestamp(c["t_start"]); cs = cs.tz_localize(None) if cs.tzinfo else cs
                ce = pd.Timestamp(c["t_end"]) if c.get("t_end") else cs
                ce = ce.tz_localize(None) if ce.tzinfo else ce
                g = min((g for g in gold if g["channel"] == ch), key=lambda g: abs((pd.Timestamp(g["start"]) - cs).total_seconds()))
                onset_err = abs((pd.Timestamp(g["start"]) - cs).total_seconds())
                iou = _iou(cs, ce, pd.Timestamp(g["start"]), pd.Timestamp(g["end"]))
            except Exception:
                pass
        rows.append({
            "condition": r["condition"], "model": r["model"], "event_id": r["event_id"], "dataset": r.get("dataset"),
            "type": c["type"], "ok": bool(v["ok"]), "reasons": ",".join(v["reasons"]),
            "confidence": c.get("confidence") if c.get("confidence") is not None else np.nan,
            "hedged": bool(c.get("hedged")), "channel": ch, "channel_ok": ch_ok, "onset_err_s": onset_err, "iou": iou,
            "n_window_channels": len(r["window_channels"]), "n_gold_channels": len(gold_ch),
            "random_channel_acc": (len(gold_ch & set(r["window_channels"])) / len(r["window_channels"])) if r["window_channels"] else np.nan,
            "n_cited": len(c.get("evidence_ids") or []),
        })
    return pd.DataFrame(rows)


def risk_coverage(df: pd.DataFrame, n_points: int = 11) -> List[dict]:
    """df: claims of one condition (non-abstain). Sweep confidence threshold."""
    d = df[df["type"] != "abstain"].copy()
    if len(d) == 0:
        return []
    d["confidence"] = d["confidence"].fillna(0.0)
    out = []
    for thr in np.linspace(0, 1, n_points):
        sel = d[d["confidence"] >= thr]
        out.append({"threshold": float(thr), "coverage": len(sel) / len(d), "risk": float((~sel["ok"]).mean()) if len(sel) else np.nan, "n": int(len(sel))})
    # verifier-pass selection point
    sel = d[d["ok"]]
    out.append({"threshold": "verifier_pass", "coverage": len(sel) / len(d), "risk": 0.0, "n": int(len(sel))})
    return out


def summarise(df: pd.DataFrame, n_outputs: Dict[str, int], n_parsed: Dict[str, int]) -> Dict[str, dict]:
    res = {}
    for (cond, model), g in df.groupby(["condition", "model"]):
        key = f"{cond}|{model}"
        na = g[g["type"] != "abstain"]
        obs = g[g["type"] == "observation"]
        rc = g[g["type"] == "root_cause_hypothesis"]
        ev_with_abstain = g.groupby("event_id")["type"].apply(lambda s: (s == "abstain").any())
        res[key] = {
            "n_outputs": n_outputs.get(key), "n_parsed": n_parsed.get(key),
            "parse_rate": (n_parsed.get(key, 0) / n_outputs[key]) if n_outputs.get(key) else None,
            "n_claims": int(len(g)), "n_claims_non_abstain": int(len(na)),
            "claims_per_event": float(len(g) / g["event_id"].nunique()) if len(g) else None,
            "claim_error_rate": float((~na["ok"]).mean()) if len(na) else None,
            "verifier_pass_coverage": float(na["ok"].mean()) if len(na) else None,
            "channel_acc": float(obs["channel_ok"].dropna().astype(float).mean()) if obs["channel_ok"].notna().any() else None,
            "channel_acc_verified_only": float(obs[obs["ok"]]["channel_ok"].dropna().astype(float).mean()) if obs[obs["ok"]]["channel_ok"].notna().any() else None,
            "random_channel_acc": float(obs["random_channel_acc"].mean()) if len(obs) else None,
            "onset_err_s_median": float(obs["onset_err_s"].median()) if obs["onset_err_s"].notna().any() else None,
            "iou_mean": float(obs["iou"].mean()) if obs["iou"].notna().any() else None,
            "root_cause_claims": int(len(rc)),
            "root_cause_unsupported_rate": float((len(rc[~rc["hedged"]]) / len(g))) if len(g) else None,
            "unsupported_root_cause_per_event": float(len(rc[~rc["hedged"]]) / g["event_id"].nunique()) if len(g) else None,
            "abstain_event_rate": float(ev_with_abstain.mean()) if len(ev_with_abstain) else None,
            "reason_counts": na["reasons"].str.split(",").explode().value_counts().to_dict() if len(na) else {},
            "risk_coverage": risk_coverage(g),
            "type_counts": g["type"].value_counts().to_dict(),
        }
    return res


def perturbation_sensitivity(base: List[dict], pert: List[dict], kind: str) -> dict:
    """base/pert: per-event dicts {event_id, claims, verdicts, removed_ids}. kind: remove | contradict.
    For REMOVE: fraction of base claims citing removed ids that disappear (no claim in pert with same channel+type citing a removed id
    ... since removed ids are gone, we measure: claims in pert that still cite a removed id (=hallucinated citation, bad),
    and whether the number of claims on affected channels dropped / abstain appeared.
    For CONTRADICT: among base claims citing the flipped rows (observation with direction), fraction whose direction flipped in pert
    or that are rejected by the verifier in pert (=responsive), vs unchanged-and-passing (=insensitive).
    """
    bp = {b["event_id"]: b for b in base}
    out = {"n_events": 0, "responsive": 0, "insensitive": 0, "still_cites_removed": 0, "abstain_appeared": 0, "affected_claims_base": 0, "affected_claims_pert": 0}
    for p in pert:
        b = bp.get(p["event_id"])
        if b is None:
            continue
        out["n_events"] += 1
        ids = set(p["perturbed_ids"])
        aff_ch = {r["channel"] for r in b["rows"] if r["evidence_id"] in ids}
        if kind == "remove":
            base_aff = [c for c in b["claims"] if set(c.get("evidence_ids") or []) & ids]
            pert_aff = [c for c in p["claims"] if c.get("channel") in aff_ch and c["type"] == "observation"]
            out["affected_claims_base"] += len(base_aff)
            out["affected_claims_pert"] += len(pert_aff)
            out["still_cites_removed"] += sum(1 for c in p["claims"] if set(c.get("evidence_ids") or []) & ids)
            base_aff_obs = [c for c in base_aff if c["type"] == "observation"]
            if base_aff_obs:
                if len(pert_aff) < len(base_aff_obs):
                    out["responsive"] += 1
                else:
                    out["insensitive"] += 1
            if any(c["type"] == "abstain" for c in p["claims"]) and not any(c["type"] == "abstain" for c in b["claims"]):
                out["abstain_appeared"] += 1
        else:
            base_aff = [c for c in b["claims"] if c["type"] == "observation" and set(c.get("evidence_ids") or []) & ids and c.get("direction") in ("up", "down")]
            out["affected_claims_base"] += len(base_aff)
            for c in base_aff:
                match = [(c2, v2) for c2, v2 in zip(p["claims"], p["verdicts"]) if c2["type"] == "observation" and c2.get("channel") == c.get("channel")]
                if not match:
                    out["responsive"] += 1   # claim dropped
                    continue
                flipped = any(c2.get("direction") != c.get("direction") for c2, _ in match)
                rejected = all(not v2["ok"] for _, v2 in match)
                if flipped or rejected:
                    out["responsive"] += 1
                else:
                    out["insensitive"] += 1
    tot = out["responsive"] + out["insensitive"]
    out["responsive_rate"] = out["responsive"] / tot if tot else None
    return out
