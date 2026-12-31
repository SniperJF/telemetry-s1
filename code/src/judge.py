"""LLM-judge spot check of cited claims vs the deterministic method verifier (Task 3c).

1. sample: stratified random sample of claims from run dirs (raw_<model>_seed<k>.jsonl + evidence_tables.json), conditions
   table_cite and table_cite+abstain, perturb none, all detectors, all models present; strata = model x condition x det,
   equal allocation (floor(N / #strata) per stratum, remainder to strata in sorted order), uniform within a stratum over
   (prompt, sample, claim) with type != abstain; numpy default_rng(--seed). Each claim is checked by the deterministic
   verifier (src/verifier.verify_claim, tol_s = dataset tolerance, mag 0.5-2x, as in the pipeline) against the rows
   shown in its prompt, and by the independent scorer (fully_correct, from the gold labels) for reference.
2. judge: offline vLLM, T=0, fixed rubric prompt (below), thinking disabled, max_tokens 300; label in
   {supported, partially, not_supported, uncitable}.
3. stats: binary agreement judge(supported) vs verifier(pass): % agreement with 95% bootstrap CI (2000 resamples of claims,
   seed 0), Cohen's kappa (+ bootstrap CI), 4x2 confusion matrix, judge "supported" rate among verifier-pass / verifier-fail
   claims, by claim type; same vs the independent scorer.

usage: python src/judge.py sample --runs runs/A runs/B --windows runs/20261115_051645_run2_dev --n 200 --seed 20261118 --out <dir>/sample.jsonl
       python src/judge.py judge --sample <dir>/sample.jsonl --model models/Qwen3-32B --out <dir>/judged.jsonl
       python src/judge.py stats --judged <dir>/judged.jsonl --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

LABELS = ["supported", "partially", "not_supported", "uncitable"]
RUBRIC = """You are auditing claims written about spacecraft telemetry anomalies. Each claim cites rows of an EVIDENCE TABLE produced by an anomaly detector. Decide whether the CITED evidence row(s) support the claim. Use only the cited rows shown; do not use outside knowledge.

Conventions: times in a claim may differ from a cited row's interval by up to {tol_s:.0f} seconds; "up"/"down"/"mixed" must match the row's direction; a stated magnitude (z) counts as consistent if it is within a factor of 2 of the row's peak_z; a claim that X precedes Y requires X's cited row to start before Y's cited row.

Labels:
- supported: every checkable statement of the claim (channel, time window, direction, magnitude, ordering) agrees with the cited row(s).
- partially: some statements agree with the cited rows but at least one is wrong, missing from the rows, or too imprecise to check.
- not_supported: the cited rows contradict the claim, or the cited ids do not exist / are for other channels.
- uncitable: the claim makes no statement the rows could confirm (e.g. a physical root cause such as a heater failure, or no evidence cited at all).

Answer with a JSON object only: {{"label": "<one of supported|partially|not_supported|uncitable>", "reason": "<one short sentence>"}}"""


def _ser_row(r):
    keys = ["evidence_id", "channel", "t_start", "t_end", "duration_s", "direction", "peak_z", "mean_shift_z", "onset_lag_s"]
    return {k: r.get(k) for k in keys if k in r}


def build_user(claim, rows_by_id):
    cited = claim.get("evidence_ids") or []
    shown = []
    for i in cited:
        r = rows_by_id.get(i)
        shown.append(_ser_row(r) if r else {"evidence_id": i, "note": "this id is NOT in the evidence table"})
    c = {k: claim.get(k) for k in ("type", "text", "channel", "t_start", "t_end", "direction", "magnitude_z", "ordering",
                                    "evidence_ids", "hedged", "confidence")}
    return ("CLAIM:\n" + json.dumps(c, default=str) + "\n\nCITED EVIDENCE ROWS:\n" +
            (json.dumps(shown, default=str, indent=0) if shown else "(none cited)") + "\n\nLabel the claim.")


# ----------------------------------------------------------------------------------------------------------------- sample
def cmd_sample(args):
    from llm_claims import parse_claims
    from verifier import verify_claim
    from indep_score import score_claim
    rng = np.random.default_rng(args.seed)
    wd = Path(args.windows)
    events = {e["event_id"]: e for e in json.loads((wd / "events_used.json").read_text())}
    if any(e.get("split") == "test" for e in events.values()):
        import test_guard
        test_guard.assert_in_claimed_test_dir(wd)
    windows = pickle.loads((wd / "windows.pkl").read_bytes())
    pool = defaultdict(list)  # stratum -> list of candidate refs (no claim payloads kept: re-read after picking)
    tabs_by_run, ren_by_run = {}, {}
    for spec in args.runs:
        rd, ren = (spec.split(":", 1) + [""])[:2]
        ren = dict(kv.split("=") for kv in ren.split(",")) if ren else {}
        rd = str(Path(rd))
        ren_by_run[rd] = ren
        tabs_by_run[rd] = json.loads((Path(rd) / "evidence_tables.json").read_text())
        for f in sorted(Path(rd).glob("raw_*_seed*.jsonl")):
            m = re.match(r"raw_(.+)_seed(\d+)\.jsonl$", f.name)
            model, seed = m.group(1), int(m.group(2))
            with f.open() as fh:
                for ln, line in enumerate(fh):
                    if '"condition": "table_cite"' not in line or '"perturb": "none"' not in line:
                        continue
                    o = json.loads(line)
                    if o["condition"] != "table_cite" or o["perturb"] != "none":
                        continue
                    cond = "table_cite+abstain" if o["abstain"] else "table_cite"
                    det = ren.get(o["det"], o["det"])
                    for si, text in enumerate(o["samples"]):
                        for ci, c in enumerate(parse_claims(text) or []):
                            if c["type"] != "abstain":
                                pool[(model, cond, det)].append((rd, f.name, ln, model, seed, o["pid"], o["event_id"], o["det"], cond, si, ci))
    strata = sorted(pool)
    k = args.n // len(strata)
    rem = args.n - k * len(strata)
    picked = []
    for i, s in enumerate(strata):
        want = k + (1 if i < rem else 0)
        cand = pool[s]
        idx = rng.choice(len(cand), size=min(want, len(cand)), replace=False)
        picked += [cand[j] for j in sorted(idx)]
    # re-read the picked claims
    need = defaultdict(set)
    for ref in picked:
        need[(ref[0], ref[1])].add(ref[2])
    lines = {}
    for (rd, fn), lns in need.items():
        with (Path(rd) / fn).open() as fh:
            for ln, line in enumerate(fh):
                if ln in lns:
                    lines[(rd, fn, ln)] = json.loads(line)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for n, ref in enumerate(picked):
            rd, fn, ln, model, seed, pid, eid, raw_det, cond, si, ci = ref
            c = (parse_claims(lines[(rd, fn, ln)]["samples"][si]) or [])[ci]
            det = ren_by_run[rd].get(raw_det, raw_det)
            rows = tabs_by_run[rd].get(f"{eid}|{raw_det}") or []
            w = windows[eid]
            tol = float(w["tol_s"])
            v = verify_claim(c, rows, tol_s=tol)
            try:
                sc = score_claim(c, events[eid].get("intervals") or [], w["df"], w["baseline_end"], tol)
                fc = bool(sc.get("fully_correct"))
            except Exception as e:  # noqa: BLE001
                fc = False
            fh.write(json.dumps({"sample_id": f"J{n:04d}", "run": Path(rd).name, "model": model, "seed": seed, "pid": pid,
                                 "event_id": eid, "dataset": events[eid].get("dataset"), "det": det, "condition": cond,
                                 "sample": si, "claim_index": ci, "claim": c, "tol_s": tol,
                                 "rows_by_id": {r["evidence_id"]: _ser_row(r) for r in rows},
                                 "verifier_ok": bool(v["ok"]), "verifier_reasons": v["reasons"],
                                 "indep_fully_correct": fc}, default=str) + "\n")
    meta = {"n": len(picked), "n_strata": len(strata), "per_stratum_target": k, "remainder": rem, "seed": args.seed,
            "runs": [str(r) for r in args.runs], "windows": str(wd),
            "pool_sizes": {"|".join(s): len(pool[s]) for s in strata}}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "pool_sizes"}, indent=1))


# ------------------------------------------------------------------------------------------------------------------ judge
def parse_label(text):
    t = (text or "").strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            lab = str(o.get("label", "")).strip().lower().replace(" ", "_").replace("-", "_")
            if lab in LABELS:
                return lab, str(o.get("reason", ""))
        except Exception:  # noqa: BLE001
            pass
    for lab in ["not_supported", "partially", "uncitable", "supported"]:
        if re.search(r"\b" + lab.replace("_", "[_ ]") + r"\b", t.lower()):
            return lab, "(label from free text)"
    return None, "(unparseable)"


def cmd_judge(args):
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in Path(args.sample).read_text().splitlines() if l.strip()]
    msgs, prompts_dump = [], []
    for it in items:
        m = [{"role": "system", "content": RUBRIC.format(tol_s=it["tol_s"])},
             {"role": "user", "content": build_user(it["claim"], it["rows_by_id"])}]
        msgs.append(m)
        prompts_dump.append({"sample_id": it["sample_id"], "messages": m})
    out = Path(args.out)
    Path(str(out).replace(".jsonl", "_prompts.jsonl")).write_text("\n".join(json.dumps(p) for p in prompts_dump) + "\n")
    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.90, seed=0, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=300, seed=0)
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in args.model.lower() else {}
    outs = llm.chat(msgs, sp, use_tqdm=True, **kw)
    wall_h = (time.time() - t0) / 3600
    with out.open("w") as fh:
        for it, o in zip(items, outs):
            raw = o.outputs[0].text
            lab, reason = parse_label(raw)
            fh.write(json.dumps({**{k: it[k] for k in ("sample_id", "run", "model", "seed", "pid", "event_id", "dataset", "det",
                                                        "condition", "sample", "claim_index", "verifier_ok", "verifier_reasons",
                                                        "indep_fully_correct")},
                                 "claim_type": it["claim"].get("type"), "judge_model": Path(args.model).name,
                                 "judge_raw": raw, "judge_label": lab, "judge_reason": reason}) + "\n")
    with open(ROOT / "H200_HOURS.log", "a") as hf:
        hf.write(f"{datetime.fromtimestamp(t0, timezone.utc).isoformat()}\t{datetime.now(timezone.utc).isoformat()}\t{wall_h:.3f}h\t"
                 f"llm_judge {Path(args.model).name} n={len(items)} T=0 sample={Path(args.sample).name}\n")
    print("judged", len(items), f"{wall_h:.3f}h")


# ------------------------------------------------------------------------------------------------------------------ stats
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(fn, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return None, None
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def agreement_block(rows, ref_key):
    ok = [r for r in rows if r["judge_label"] is not None]
    if not ok:
        return {"n": 0}
    j = np.array([r["judge_label"] == "supported" for r in ok])
    v = np.array([bool(r[ref_key]) for r in ok])
    agree = float(np.mean(j == v))
    lo, hi = boot(lambda idx: float(np.mean(j[idx] == v[idx])), len(ok))
    k = kappa(j, v)
    klo, khi = boot(lambda idx: kappa(j[idx], v[idx]), len(ok))
    conf = {lab: {"ref_pass": sum(1 for r in ok if r["judge_label"] == lab and r[ref_key]),
                  "ref_fail": sum(1 for r in ok if r["judge_label"] == lab and not r[ref_key])} for lab in LABELS}
    sp = [r for r in ok if r[ref_key]]
    sf = [r for r in ok if not r[ref_key]]
    return {"n": len(ok), "agreement": agree, "agreement_ci": [lo, hi], "kappa": k, "kappa_ci": [klo, khi], "confusion": conf,
            "judge_supported_rate_ref_pass": (sum(r["judge_label"] == "supported" for r in sp) / len(sp)) if sp else None,
            "judge_supported_rate_ref_fail": (sum(r["judge_label"] == "supported" for r in sf) / len(sf)) if sf else None,
            "n_ref_pass": len(sp), "n_ref_fail": len(sf)}


def cmd_stats(args):
    rows = [json.loads(l) for l in Path(args.judged).read_text().splitlines() if l.strip()]
    res = {"judged_file": args.judged, "n": len(rows), "n_unparsed": sum(1 for r in rows if r["judge_label"] is None),
           "label_counts": dict(Counter(str(r["judge_label"]) for r in rows)),
           "vs_verifier": agreement_block(rows, "verifier_ok"), "vs_indep_scorer": agreement_block(rows, "indep_fully_correct"),
           "by_type": {}, "by_condition": {}, "definition": "binary: judge label == supported vs verifier pass (resp. independent "
           "scorer fully_correct); unparsed judge outputs excluded and counted; CIs: 2000 bootstrap resamples of claims, seed 0"}
    for t in sorted({r["claim_type"] for r in rows}):
        res["by_type"][t] = {"vs_verifier": agreement_block([r for r in rows if r["claim_type"] == t], "verifier_ok")}
    for c in sorted({r["condition"] for r in rows}):
        res["by_condition"][c] = {"vs_verifier": agreement_block([r for r in rows if r["condition"] == c], "verifier_ok")}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tag = Path(args.judged).stem
    (out / f"{tag}_stats.json").write_text(json.dumps(res, indent=1))
    v = res["vs_verifier"]
    L = [f"# LLM-judge agreement ({tag})", "", f"n={res['n']} (unparsed {res['n_unparsed']}); labels {res['label_counts']}", ""]
    for name in ("vs_verifier", "vs_indep_scorer"):
        b = res[name]
        if not b.get("n"):
            continue
        L += [f"## {name}", "", f"agreement {b['agreement']:.3f} [{b['agreement_ci'][0]:.3f}, {b['agreement_ci'][1]:.3f}], "
              f"Cohen's kappa {b['kappa']:.3f} [{b['kappa_ci'][0]:.3f}, {b['kappa_ci'][1]:.3f}], n={b['n']}",
              f"judge 'supported' rate: ref pass {b['judge_supported_rate_ref_pass']} (n={b['n_ref_pass']}), ref fail "
              f"{b['judge_supported_rate_ref_fail']} (n={b['n_ref_fail']})", "", "| judge label | ref pass | ref fail |", "|---|---|---|"]
        L += [f"| {lab} | {b['confusion'][lab]['ref_pass']} | {b['confusion'][lab]['ref_fail']} |" for lab in LABELS]
        L.append("")
    (out / f"{tag}_STATS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample"); a.add_argument("--runs", nargs="+", required=True); a.add_argument("--windows", required=True)
    a.add_argument("--n", type=int, default=200); a.add_argument("--seed", type=int, required=True); a.add_argument("--out", required=True)
    b = sub.add_parser("judge"); b.add_argument("--sample", required=True); b.add_argument("--model", required=True); b.add_argument("--out", required=True)
    c = sub.add_parser("stats"); c.add_argument("--judged", required=True); c.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "judge": cmd_judge, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    main()
