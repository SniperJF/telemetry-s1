"""Verify the scorer-robustness fix: rescore existing raw_*.jsonl files with the OLD and the NEW independent scorer
(CPU only, no inference) and report every claim whose score changed, plus a metric-by-metric comparison of the
backed-up indep_sum_*.json (old) against freshly computed summaries (new).

usage:
  python src/rescore_compare.py --run runs/20261115_055836_scale \
      --old-scorer runs/20261115_055836_scale/pre_robustfix/indep_score_pre_robustfix.py \
      --backup-dir runs/20261115_055836_scale/pre_robustfix \
      --out runs/20261115_055836_scale/pre_robustfix/compare [--models M1 M2] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import run_scale  # noqa: E402  (new code)
from run_scale import score_samples, summarise_clustered, malformed_report  # noqa: E402
from indep_score import log, MALFORMED_KINDS  # noqa: E402

FIELDS = ("type", "fully_correct", "eligible", "channel_ok", "interval_ok", "dir_ok", "mag_ok", "iou", "onset_err_s", "unsupported")
METRICS = ("claim_precision", "channel_acc", "iou", "direction_acc", "unsupported_root_cause_per_event",
           "abstain_event_rate", "claims_per_event")


def load_old_scorer(path: Path):
    spec = importlib.util.spec_from_file_location("indep_score_pre_robustfix", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_prompts(run_dir: Path, windows):
    prompts = json.loads((run_dir / "prompts_index.json").read_text())
    for p in prompts:
        p["tol_s"] = float(windows[p["event_id"]]["tol_s"])
    return prompts


def load_raw(raw_f: Path, prompts):
    by_pid = {}
    with raw_f.open() as f:
        for line in f:
            o = json.loads(line)
            by_pid[o["pid"]] = o["samples"]
    return [by_pid[p["pid"]] for p in prompts]


def score_with(score_fn, prompts, texts_n, events, windows, model, seed, n_samples):
    """Run run_scale.score_samples with a swapped-in claim scorer (old or new)."""
    orig = run_scale.score_claim
    run_scale.score_claim = score_fn
    try:
        return score_samples(prompts, texts_n, events, windows, model, seed, n_samples)
    finally:
        run_scale.score_claim = orig


def _num_eq(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return a == b


def compare_summaries(old: dict, new: dict):
    diffs = []
    for g in sorted(set(old) | set(new)):
        if g not in old or g not in new:
            diffs.append({"group": g, "metric": "(group)", "old": g in old, "new": g in new})
            continue
        for k in ("n_events", "n_clustered_eligible", "aurc"):
            if not _num_eq(old[g].get(k), new[g].get(k)):
                diffs.append({"group": g, "metric": k, "old": old[g].get(k), "new": new[g].get(k)})
        for m in METRICS:
            for q in ("mean", "lo", "hi", "n"):
                a, b = (old[g].get(m) or {}).get(q), (new[g].get(m) or {}).get(q)
                if not _num_eq(a, b):
                    diffs.append({"group": g, "metric": f"{m}.{q}", "old": a, "new": b})
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--reuse-run", default=str(ROOT / "runs" / "20261115_051645_run2_dev"))
    ap.add_argument("--old-scorer", required=True)
    ap.add_argument("--backup-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    run_dir, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "new_check").mkdir(exist_ok=True)
    cfg = json.loads(json.dumps(__import__("yaml").safe_load((run_dir / "config.yaml").read_text())))
    n_samples = int(cfg.get("n_samples", 8))
    old = load_old_scorer(Path(args.old_scorer))
    events = json.loads((Path(args.reuse_run) / "events_used.json").read_text())
    windows = pickle.loads((Path(args.reuse_run) / "windows.pkl").read_bytes())
    prompts = load_prompts(run_dir, windows)
    ev_by_g_all = defaultdict(set)
    report = {"files": {}, "summary_diffs": {}, "claim_diffs_total": 0}
    md = ["# Scorer-robustness fix: old vs new scorer on existing raw outputs", "",
          f"run={run_dir.name} old_scorer={args.old_scorer}", ""]
    raw_files = sorted(run_dir.glob("raw_*_seed*.jsonl"))
    for raw_f in raw_files:
        stem = raw_f.name[len("raw_"):-len(".jsonl")]
        model, seed = stem.rsplit("_seed", 1)
        seed = int(seed)
        if args.models and model not in args.models:
            continue
        if args.seeds is not None and seed not in args.seeds:
            continue
        log("rescoring", model, "seed", seed)
        texts_n = load_raw(raw_f, prompts)
        ev_by_g = defaultdict(set)
        for p in prompts:
            g = f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}|{model}|seed{seed}"
            ev_by_g[g].add(p["event_id"])
        ev_by_g = {k: sorted(v) for k, v in ev_by_g.items()}
        # NEW
        recs_new, clustered_new = score_with(run_scale.__dict__["score_claim"], prompts, texts_n, events, windows, model, seed, n_samples)
        mrep = malformed_report(recs_new, model, seed)
        summ_new = summarise_clustered(clustered_new, ev_by_g, mrep["per_group"])
        json.dump(summ_new, open(out / "new_check" / f"indep_sum_{model}_seed{seed}.json", "w"), indent=1, default=str)
        json.dump(mrep, open(out / "new_check" / f"malformed_{model}_seed{seed}.json", "w"), indent=1, default=str)
        entry = {"n_claims": len(recs_new), "malformed_total": mrep["total"], "scorer_exceptions_new": mrep["scorer_exceptions"]}
        # OLD (may crash: that is the bug being fixed)
        old_err = None
        try:
            recs_old, clustered_old = score_with(old.score_claim, prompts, texts_n, events, windows, model, seed, n_samples)
            # the new score_samples wraps exceptions; detect old-scorer failures via the scorer_exception marker
            n_old_exc = sum(1 for r in recs_old if str(r["score"].get("time_status") or "").startswith("scorer_exception"))
            if n_old_exc:
                old_err = f"old scorer raised on {n_old_exc} claims (would have crashed the run)"
        except Exception as e:  # pragma: no cover
            old_err = f"{type(e).__name__}: {e}"
            recs_old, clustered_old = None, None
        entry["old_scorer_error"] = old_err
        diffs = []
        trans = Counter()
        if recs_old is not None:
            assert len(recs_old) == len(recs_new), "claim lists must align 1:1 (same parser)"
            for ro, rn in zip(recs_old, recs_new):
                so, sn = ro["score"], rn["score"]
                ch = {f: (so.get(f), sn.get(f)) for f in FIELDS if not _num_eq(so.get(f), sn.get(f))}
                if str(so.get("time_status") or "").startswith("scorer_exception"):
                    ch["_old_crashed"] = (True, False)
                if ch:
                    kind = sn.get("malformed") or sn.get("time_status") or "none"
                    key = f"{kind}: " + ", ".join(f"{f} {a}->{b}" for f, (a, b) in sorted(ch.items()))
                    trans[key] += 1
                    diffs.append({"group": rn["group"], "event_id": rn["event_id"], "pid": rn["pid"], "sample": rn["sample"],
                                  "t_start": rn["claim"].get("t_start"), "t_end": rn["claim"].get("t_end"),
                                  "channel": rn["claim"].get("channel"), "direction": rn["claim"].get("direction"),
                                  "new_malformed": sn.get("malformed"), "time_status": sn.get("time_status"),
                                  "changed": {f: {"old": a, "new": b} for f, (a, b) in ch.items()}})
            with (out / f"claim_diffs_{model}_seed{seed}.jsonl").open("w") as f:
                for d in diffs:
                    f.write(json.dumps(d, default=str) + "\n")
            # old summary recomputed from old per-claim scores (sanity check vs the backed-up file)
            summ_old_recomputed = summarise_clustered(clustered_old, ev_by_g, None)
            entry["old_recomputed_vs_backup_diffs"] = None
        entry["n_claims_changed"] = len(diffs)
        entry["transitions"] = dict(trans)
        # metric comparison vs the backed-up indep_sum
        bk = Path(args.backup_dir) / f"indep_sum_{model}_seed{seed}.json"
        if bk.exists():
            summ_old = json.loads(bk.read_text())
            sd = compare_summaries(summ_old, summ_new)
            entry["summary_diffs"] = sd
            if recs_old is not None:
                entry["old_recomputed_vs_backup_diffs"] = compare_summaries(summ_old, summ_old_recomputed)
        else:
            entry["summary_diffs"] = None
        report["files"][f"{model}|seed{seed}"] = entry
        report["claim_diffs_total"] += len(diffs)
        t = mrep["total"]
        md.append(f"## {model} seed {seed}")
        md.append(f"- claims: {len(recs_new)}; observation claims: {t['n_observation_claims']}; malformed: {t['total']} "
                  f"(unparseable {t['unparseable']}, out_of_range {t['out_of_range']}, unsliceable {t['unsliceable']}); "
                  f"missing_time {t['missing_time']}")
        md.append(f"- old scorer: {'OK' if not old_err else old_err}")
        md.append(f"- claims whose score changed old->new: {len(diffs)}")
        for k, v in sorted(trans.items(), key=lambda kv: -kv[1]):
            md.append(f"  - {v} x {k}")
        if entry.get("summary_diffs") is None:
            md.append("- backed-up summary: none")
        elif not entry["summary_diffs"]:
            md.append("- backed-up indep_sum vs new: IDENTICAL on all groups/metrics (mean, lo, hi, n, n_events, aurc)")
        else:
            md.append(f"- backed-up indep_sum vs new: {len(entry['summary_diffs'])} differing values")
            for d in entry["summary_diffs"][:60]:
                md.append(f"  - {d['group']} {d['metric']}: {d['old']} -> {d['new']}")
        if entry.get("old_recomputed_vs_backup_diffs") is not None:
            n = len(entry["old_recomputed_vs_backup_diffs"])
            md.append(f"- sanity: old scorer recomputed here vs backed-up file: {'identical' if n == 0 else f'{n} differences'}")
        md.append("")
        json.dump(report, open(out / "report.json", "w"), indent=1, default=str)
        (out / "REPORT.md").write_text("\n".join(md) + "\n")
    log("done", out)


if __name__ == "__main__":
    main()
