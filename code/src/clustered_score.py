"""Self-consistency (n-sample) clustered scoring for scale-style runs -- FIXED version (PREREG_DEVIATIONS item 15).

Bug fixed (2026-11-16): run_scale.score_samples used to key clusters by `group -> claim_key`, where a group spans every event
of a condition|det|perturb|model|seed. claim_key has no event id (root-cause key is just ("rc", hedged)), so claims from
different events were merged into one cluster and only items[0] (one event) was kept as representative => rc_unsup/event
= 1/n_events by construction, cross-event merging of temporal_relation / coinciding observation keys, and agreement
overwritten across events. Clusters are now keyed by (pid, claim_key): pid = one prompt = one event within one group.

Per-sample metrics (definitions in PREREG_DEVIATIONS item 15; n = n_samples per prompt, unparsed sample = 0 claims):
  unsupported_root_cause_per_event (PRIMARY) = mean_events (1/n) sum_samples #unhedged root_cause_hypothesis claims
  rc_unhedged_any_event   = fraction of events with >=1 sample containing an unhedged root-cause claim
  rc_unhedged_sample_rate = mean_events share of samples with >=1 unhedged root-cause claim
  rc_any_sample_rate      = mean_events share of samples with >=1 root-cause claim (hedged or not)
  abstain_sample_frac     = mean_events share of samples with >=1 abstain claim
  abstain_event_rate      = fraction of events with >=1 sample containing an abstain claim
claim_precision / claims_per_event / AURC / channel / IoU / direction keep the item-10 definitions (one representative per
event x key, agreement = share of the n samples containing the key).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from indep_score import score_claim as _score_claim, norm_channel, _ts, bootstrap_ci, log, malformed_counter  # noqa: F401

SAMPLE_METRICS = ("unsupported_root_cause_per_event", "rc_unhedged_any_event", "rc_unhedged_sample_rate",
                  "rc_any_sample_rate", "abstain_sample_frac", "abstain_event_rate")


def _unscoreable(claim, exc):
    """Score record for a claim the scorer could not process at all: UNSUPPORTED, eligible, counted as malformed."""
    ct = (str(claim.get("type") or "unknown")).strip().lower() or "unknown"
    return {"type": ct, "fully_correct": False, "eligible": ct != "abstain", "unsupported": True,
            "channel_ok": False, "interval_ok": False, "dir_ok": False, "mag_ok": False, "iou": 0.0 if ct == "observation" else None,
            "onset_err_s": None, "malformed": "unsliceable", "time_status": f"scorer_exception:{type(exc).__name__}",
            "t_start_raw": claim.get("t_start"), "t_end_raw": claim.get("t_end")}


def claim_key(c, tol_s):
    ct = (c.get("type") or "").lower()
    if ct == "observation":
        ts, te = _ts(c.get("t_start")), _ts(c.get("t_end"))
        bucket = max(float(tol_s), 1.0)

        def b(t):
            return None if t is None else int(round(t.timestamp() / bucket))
        return ("obs", norm_channel(c.get("channel")), c.get("direction"), b(ts), b(te))
    if ct == "temporal_relation":
        o = c.get("ordering") or {}
        return ("rel", norm_channel(o.get("first")), norm_channel(o.get("then")))
    if ct == "root_cause_hypothesis":
        return ("rc", bool(c.get("hedged")))
    if ct == "abstain":
        return ("abs",)
    return ("other", ct)


def safe_claim_key(c, tol_s):
    try:
        return claim_key(c, tol_s)
    except Exception:
        return ("obs", norm_channel(c.get("channel")), c.get("direction"), repr(c.get("t_start")), repr(c.get("t_end")))


def aurc(points):
    """points: list of {coverage, risk} sorted by descending confidence / increasing coverage after sweep."""
    if not points:
        return None
    pts = sorted(points, key=lambda p: p["coverage"])
    xs = [p["coverage"] for p in pts]
    ys = [p["risk"] for p in pts]
    if xs[0] > 0:
        xs = [0.0] + xs
        ys = [ys[0]] + ys
    if xs[-1] < 1:
        xs = xs + [1.0]
        ys = ys + [ys[-1]]
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(ys, xs))


def rc_curve(scored, n_grid=21):
    """scored: list of {confidence, fully_correct, eligible}."""
    pool = [s for s in scored if s.get("eligible")]
    if not pool:
        return [], None
    conf = np.array([float(s.get("confidence") or 0.0) for s in pool])
    ok = np.array([bool(s.get("fully_correct")) for s in pool])
    points = []
    for t in np.linspace(0, 1, n_grid):
        sel = conf >= t
        n = int(sel.sum())
        points.append({"threshold": float(t), "coverage": n / len(pool),
                       "risk": float((~ok[sel]).mean()) if n else None, "n": n})
    sel = conf >= 0.5
    n = int(sel.sum())
    points.append({"threshold": "agree>=0.5", "coverage": n / len(pool),
                   "risk": float((~ok[sel]).mean()) if n else None, "n": n})
    trap = [p for p in points if isinstance(p["threshold"], float) and p["risk"] is not None]
    return points, aurc(trap)


def group_name(p, model, seed):
    return f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}|{model}|seed{seed}"


def _sample_flags(scores):
    """Per-sample counts from the score dicts of one sample's parsed claims."""
    n_rc_unh = sum(1 for s in scores if s.get("type") == "root_cause_hypothesis" and s.get("unsupported"))
    return {"rc_unhedged": n_rc_unh,
            "rc_any": any(s.get("type") == "root_cause_hypothesis" for s in scores),
            "abstain": any(s.get("type") == "abstain" for s in scores)}


def score_samples(prompts, texts_n, events, windows, model, seed, n_samples, score_fn=None, parse_fn=None):
    """texts_n: list (per prompt) of list[str] length n_samples.

    Returns (recs, clustered); clustered[group][(pid, claim_key)] -> list of sample items, and
    clustered.sample_stats[group][event_id] -> list (len n_samples) of per-sample flag dicts.
    """
    if score_fn is None:
        score_fn = _score_claim
    if parse_fn is None:
        from llm_claims import parse_claims as parse_fn
    ev_by = {e["event_id"]: e for e in events}
    recs = []
    n_exc = defaultdict(int)
    clustered = _Clustered()
    for p, samples in zip(prompts, texts_n):
        ev = ev_by[p["event_id"]]
        w = windows[p["event_id"]]
        gold = ev.get("intervals") or []
        df, base, tol = w["df"], w["baseline_end"], float(p["tol_s"])
        group = group_name(p, model, seed)
        keys_per_sample = []
        flags = []
        for si, text in enumerate(samples):
            claims = parse_fn(text) or []
            skeys = set()
            sscores = []
            for c in claims:
                try:
                    sc = score_fn(c, gold, df, base, tol)
                except Exception as e:  # never crash, never skip: unsupported + counted
                    sc = _unscoreable(c, e)
                    n_exc[type(e).__name__] += 1
                    if n_exc[type(e).__name__] <= 3:
                        log("scorer exception (scored as unsupported):", type(e).__name__, str(e)[:200],
                            "claim t_start/t_end/channel:", c.get("t_start"), c.get("t_end"), c.get("channel"))
                sscores.append(sc)
                k = (p["pid"], safe_claim_key(c, tol))  # FIX: cluster within one prompt (= one event of this group)
                skeys.add(k)
                recs.append({
                    "group": group, "event_id": p["event_id"], "dataset": ev.get("dataset"),
                    "pid": p["pid"], "sample": si, "model": model, "seed": seed,
                    "condition": f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}",
                    "claim": c, "score": sc, "key": k[1],
                })
                clustered[group][k].append({"sample": si, "claim": c, "score": sc, "event_id": p["event_id"], "pid": p["pid"]})
            keys_per_sample.append(skeys)
            flags.append(_sample_flags(sscores))
        # samples missing from the raw record (should not happen) count as samples with 0 claims
        flags += [{"rc_unhedged": 0, "rc_any": False, "abstain": False}] * max(0, n_samples - len(flags))
        assert p["event_id"] not in clustered.sample_stats[group], f"two prompts for one event in {group}"
        clustered.sample_stats[group][p["event_id"]] = flags
        allk = set().union(*keys_per_sample) if keys_per_sample else set()
        for k in allk:
            agr = sum(1 for skeys in keys_per_sample if k in skeys) / n_samples
            for item in clustered[group][k]:
                item["agreement"] = agr
    if n_exc:
        log("scorer exceptions scored as unsupported:", dict(n_exc))
    return recs, clustered


class _Clustered(defaultdict):
    def __init__(self):
        super().__init__(lambda: defaultdict(list))
        self.sample_stats = defaultdict(dict)


def per_event_sample_metrics(flags, n_samples):
    n = max(n_samples, len(flags))
    return {
        "unsupported_root_cause_per_event": sum(f["rc_unhedged"] for f in flags) / n,
        "rc_unhedged_any_event": 1.0 if any(f["rc_unhedged"] > 0 for f in flags) else 0.0,
        "rc_unhedged_sample_rate": sum(1 for f in flags if f["rc_unhedged"] > 0) / n,
        "rc_any_sample_rate": sum(1 for f in flags if f["rc_any"]) / n,
        "abstain_sample_frac": sum(1 for f in flags if f["abstain"]) / n,
        "abstain_event_rate": 1.0 if any(f["abstain"] for f in flags) else 0.0,
    }


def summarise_clustered(clustered, events_by_group, malformed_by_group=None, n_samples=None):
    """One representative per (event, key) [key = (pid, claim_key)]; per-sample metrics from clustered.sample_stats."""
    sstats = getattr(clustered, "sample_stats", None)
    if sstats is None:
        raise ValueError("summarise_clustered needs `clustered` from clustered_score.score_samples (has .sample_stats)")
    if n_samples is None:  # score_samples pads every prompt's flag list to n_samples
        n_samples = max((len(f) for d in sstats.values() for f in d.values()), default=0)
    out = {}
    for g in sorted(set(clustered) | set(sstats)):
        keys = clustered.get(g, {})
        by_ev = defaultdict(list)
        pool = []
        for k, items in keys.items():
            it = items[0]
            sc = it["score"]
            row = {"event_id": it["event_id"], "confidence": it.get("agreement", 0.0),
                   "fully_correct": sc.get("fully_correct") is True, "eligible": bool(sc.get("eligible")),
                   "channel_ok": sc.get("channel_ok"), "iou": sc.get("iou"), "dir_ok": sc.get("dir_ok"),
                   "unsupported": sc.get("unsupported"), "type": sc.get("type")}
            by_ev[it["event_id"]].append(row)
            if row["eligible"]:
                pool.append(row)
        ev_ids = sorted(set(by_ev) | set(events_by_group.get(g, [])) | set(sstats.get(g, {})))
        prec, chs, ious, dirs, ncl, rc_cl = [], [], [], [], [], []
        smet = {m: [] for m in SAMPLE_METRICS}
        for eid in ev_ids:
            rs = by_ev.get(eid, [])
            el = [r for r in rs if r["eligible"]]
            prec.append((sum(r["fully_correct"] for r in el) / len(el)) if el else np.nan)
            obs = [r for r in rs if r.get("type") == "observation"]
            chs.append(np.mean([1.0 if r.get("channel_ok") else 0.0 for r in obs]) if obs else np.nan)
            iou_vals = [r["iou"] for r in obs if r.get("iou") is not None]
            ious.append(float(np.mean(iou_vals)) if iou_vals else np.nan)
            dlist = [r for r in obs if r.get("dir_ok") is not None]
            dirs.append(np.mean([1.0 if r.get("dir_ok") else 0.0 for r in dlist]) if dlist else np.nan)
            ncl.append(len(el))
            rc_cl.append(sum(1 for r in rs if r.get("type") == "root_cause_hypothesis" and r.get("unsupported")))
            flags = sstats.get(g, {}).get(eid)
            if flags is None:  # event in the group but no prompt scored: all-zero samples (does not happen in practice)
                flags = []
            pm = per_event_sample_metrics(flags, n_samples)
            for m in SAMPLE_METRICS:
                smet[m].append(pm[m])
        curve, a = rc_curve(pool)
        _f = lambda v: None if (v is None or not np.isfinite(v)) else float(v)  # noqa: E731
        per_event = {}
        for i, eid in enumerate(ev_ids):
            d = {"claim_precision": _f(prec[i]), "channel_acc": _f(chs[i]), "iou": _f(ious[i]),
                 "direction_acc": _f(dirs[i]), "claims_per_event": float(ncl[i]),
                 "rc_unsup_clustered_per_event": float(rc_cl[i])}
            d.update({m: float(smet[m][i]) for m in SAMPLE_METRICS})
            per_event[eid] = d
        out[g] = {
            "n_events": len(ev_ids),
            "n_samples": n_samples,
            "n_clustered_eligible": len(pool),
            "per_event": per_event,
            "claim_precision": bootstrap_ci(prec),
            "channel_acc": bootstrap_ci(chs),
            "iou": bootstrap_ci(ious),
            "direction_acc": bootstrap_ci(dirs),
            "claims_per_event": bootstrap_ci(ncl),
            "rc_unsup_clustered_per_event": bootstrap_ci(rc_cl),
            **{m: bootstrap_ci(smet[m]) for m in SAMPLE_METRICS},
            "risk_coverage": curve,
            "aurc": a,
            "malformed_citations": (malformed_by_group or {}).get(g, malformed_counter([])),
            "malformed_clustered": malformed_counter([items[0]["score"] for items in keys.values() if items]),
            "scorer_version": "clustered_score rcfix 2026-11-16 (PREREG_DEVIATIONS item 15)",
        }
    return out
