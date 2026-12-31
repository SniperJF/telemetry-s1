"""Health check of eval output files and LoRA training logs, so summaries never mislabel failures.

Used by lora_summary.py, aggregate_seeds.py and write_status.py. Distinguishes:
  * missing        -- no raw_/indep_sum_ file for the model x seed;
  * empty          -- files exist but 0 parseable claims / 0 scored groups (reports n_samples, n_claims,
                      fraction unparseable and fraction degenerate = repetition of a short unit, e.g. "locklock...");
  * ok             -- files exist and contain scored groups.
Training health: first logged non-finite loss step, last finite logged step, val losses (train_log.jsonl).
CPU only; never reads the locked test split.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def is_degenerate(text: str, max_unit: int = 32, min_reps: int = 4) -> bool:
    """True if the (stripped) text is a repetition of one short unit (<= max_unit chars, >= min_reps repeats),
    allowing a truncated final repeat; also True for empty output."""
    if text is None:
        return True
    s = text.strip()
    if not s:
        return True
    for k in range(1, min(max_unit, len(s) // min_reps) + 1):
        unit = s[:k]
        if (unit * (len(s) // k + 1))[:len(s)] == s:
            return True
    return False


def scan_raw(raw_path: Path, max_examples: int = 3) -> dict:
    """Count samples, parseable samples, claims and degenerate samples in a raw_<model>_seed<k>.jsonl file."""
    from llm_claims import parse_claims
    n_rec = n_samp = n_parse = n_claims = n_deg = 0
    units = Counter()
    examples = []
    with raw_path.open() as f:
        for line in f:
            rec = json.loads(line)
            n_rec += 1
            for s in rec.get("samples") or []:
                n_samp += 1
                cl = parse_claims(s)
                if cl:
                    n_parse += 1
                    n_claims += len(cl)
                if is_degenerate(s):
                    n_deg += 1
                    st = (s or "").strip()
                    units[st[:12]] += 1
                if not cl and len(examples) < max_examples:
                    examples.append((s or "")[:80])
    return {"n_records": n_rec, "n_samples": n_samp, "n_parseable_samples": n_parse, "n_claims": n_claims,
            "n_degenerate_samples": n_deg,
            "frac_unparseable": (1 - n_parse / n_samp) if n_samp else None,
            "frac_degenerate": (n_deg / n_samp) if n_samp else None,
            "top_degenerate_prefixes": units.most_common(3), "unparseable_examples": examples}


def model_seed_health(run_dir: Path, model: str, scan: bool = True) -> dict:
    """seed -> health record for every seed with any eval file for `model` in run_dir."""
    run_dir = Path(run_dir)
    seeds = set()
    for pat in (f"raw_{model}_seed*.jsonl", f"indep_sum_{model}_seed*.json", f"malformed_{model}_seed*.json"):
        for f in run_dir.glob(pat):
            m = re.search(r"_seed(\d+)\.json", f.name)
            if m:
                seeds.add(int(m.group(1)))
    out = {}
    for s in sorted(seeds):
        raw = run_dir / f"raw_{model}_seed{s}.jsonl"
        ind = run_dir / f"indep_sum_{model}_seed{s}.json"
        mal = run_dir / f"malformed_{model}_seed{s}.json"
        h = {"raw_exists": raw.exists(), "indep_sum_exists": ind.exists(), "malformed_exists": mal.exists()}
        if ind.exists():
            d = json.loads(ind.read_text())
            h["n_scored_groups"] = len(d)
        if mal.exists():
            h["malformed_n_claims"] = json.loads(mal.read_text()).get("n_claims")
        if scan and raw.exists():
            h.update(scan_raw(raw))
        if h.get("n_scored_groups"):
            h["status"] = "ok"
        elif raw.exists() or ind.exists():
            h["status"] = "empty"  # files present, nothing scoreable
        else:
            h["status"] = "missing"
        out[s] = h
    return out


def summarize_health(per_seed: dict) -> dict:
    """Collapse per-seed health into one record: status in {missing, empty, partial, ok}."""
    if not per_seed:
        return {"status": "missing", "seeds": []}
    st = {h["status"] for h in per_seed.values()}
    status = "ok" if st == {"ok"} else ("empty" if st == {"empty"} else "partial")
    agg = {"status": status, "seeds": sorted(per_seed)}
    for k in ("n_samples", "n_parseable_samples", "n_claims", "n_degenerate_samples"):
        vals = [h.get(k) for h in per_seed.values() if h.get(k) is not None]
        agg[k] = int(sum(vals)) if vals else None
    if agg.get("n_samples"):
        agg["frac_degenerate"] = agg["n_degenerate_samples"] / agg["n_samples"]
        agg["frac_unparseable"] = 1 - agg["n_parseable_samples"] / agg["n_samples"]
    pref = Counter()
    for h in per_seed.values():
        for u, c in h.get("top_degenerate_prefixes") or []:
            pref[u] += c
    agg["top_degenerate_prefixes"] = pref.most_common(3)
    return agg


def train_health(lora_dir: Path) -> dict | None:
    """Parse train_log.jsonl / train_summary.json of one LoRA adapter dir."""
    lora_dir = Path(lora_dir)
    tl = lora_dir / "train_log.jsonl"
    if not tl.exists():
        return None
    first_bad = last_finite = None
    val = []
    n_logged = 0
    with tl.open() as f:
        for line in f:
            r = json.loads(line)  # python json accepts NaN
            if "epoch_end" in r:
                v = r.get("val_loss")
                val.append({"epoch": r["epoch_end"], "step": r.get("step"), "val_loss": v})
                continue
            if "loss" not in r:
                continue
            n_logged += 1
            ok = r["loss"] is not None and math.isfinite(r["loss"])
            if ok and first_bad is None:
                last_finite = r["step"]
            if not ok and first_bad is None:
                first_bad = r["step"]
    out = {"n_logged_steps": n_logged, "first_nonfinite_logged_step": first_bad, "last_finite_logged_step_before": last_finite,
           "val_loss": val, "val_loss_finite": bool(val) and all(v["val_loss"] is not None and math.isfinite(v["val_loss"]) for v in val)}
    ts = lora_dir / "train_summary.json"
    if ts.exists():
        t = json.loads(ts.read_text())
        out["log_every"] = (t.get("args") or {}).get("log_every")
        out["steps"] = t.get("steps")
        out["merged"] = t.get("merged")
        out["refused_merge_reason"] = t.get("refused_merge_reason")
        out["nonfinite_steps_skipped"] = t.get("nonfinite_steps_skipped")
    out["diverged"] = first_bad is not None or (bool(val) and not out["val_loss_finite"])
    return out


def fmt_health(h: dict) -> str:
    if h.get("status") == "missing":
        return "eval files MISSING (not run or not finished)"
    s = (f"eval files PRESENT, status={h['status']}: seeds {h.get('seeds')}, n_samples={h.get('n_samples')}, "
         f"parseable samples={h.get('n_parseable_samples')}, n_claims={h.get('n_claims')}")
    if h.get("frac_degenerate") is not None:
        s += f", degenerate (single repeated unit) samples={h['n_degenerate_samples']} ({h['frac_degenerate']:.1%})"
    if h.get("top_degenerate_prefixes"):
        s += f", most common degenerate prefix {h['top_degenerate_prefixes'][0][0]!r}"
    return s


def fmt_train(t: dict | None) -> str:
    if not t:
        return "no train_log.jsonl"
    if t["diverged"]:
        le = t.get("log_every") or "?"
        s = (f"training DIVERGED: first non-finite logged loss at step {t['first_nonfinite_logged_step']} "
             f"(logged every {le} steps; last finite logged step {t['last_finite_logged_step_before']}), "
             f"val_loss {[v['val_loss'] for v in t['val_loss']]}")
    else:
        s = f"training finite: {t['n_logged_steps']} logged steps, val_loss {[v['val_loss'] for v in t['val_loss']]}"
    if t.get("refused_merge_reason"):
        s += f"; merge refused: {t['refused_merge_reason']}"
    return s
