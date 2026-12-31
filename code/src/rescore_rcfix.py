"""CPU rescoring of a scale-style run with the clustering fix (PREREG_DEVIATIONS item 15). No inference, DEV only.

For every raw_<model>_seed<k>.jsonl in --run:
  * score with clustered_score (FIXED: clusters per (pid, claim_key)) -> new indep_sum_*.json / malformed_*.json
  * recompute the OLD (pre-fix) summaries with the backed-up pre-fix run_scale module on the SAME claim scores, and check
    they reproduce the backed-up indep_sum files (reproduction check of the bug)
  * direct cross-check: per group x event, count unhedged root_cause_hypothesis claims straight from
    llm_claims.parse_claims (no scorer, no clustering) and compare with the fixed per-event metrics
  * write <backup>/compare/<model>_seed<k>.json with old vs new per metric and the cross-check result
Old indep_sum/malformed/indep_scores/seed_agg/kill_test files must already be in --backup-dir (the script refuses otherwise).

usage: nice -n 19 python src/rescore_rcfix.py --run runs/20261115_055836_scale --reuse-run runs/20261115_051645_run2_dev \
          --backup-dir runs/20261115_055836_scale/backup_pre_rcfix --workers 6
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clustered_score as cs  # noqa: E402
from indep_score import score_claim, log  # noqa: E402
from llm_claims import parse_claims  # noqa: E402

CMP_METRICS = ("claim_precision", "channel_acc", "iou", "direction_acc", "unsupported_root_cause_per_event",
               "abstain_event_rate", "claims_per_event")

G = {}


def _init(run, reuse, backup):
    G["run"], G["backup"] = Path(run), Path(backup)
    reuse = Path(reuse)
    G["events"] = json.loads((reuse / "events_used.json").read_text())
    G["windows"] = pickle.loads((reuse / "windows.pkl").read_bytes())
    prompts = json.loads((G["run"] / "prompts_index.json").read_text())
    for p in prompts:
        p["tol_s"] = float(G["windows"][p["event_id"]]["tol_s"])
    G["prompts"] = prompts
    spec = importlib.util.spec_from_file_location("run_scale_pre_rcfix", str(G["backup"] / "run_scale_pre_rcfix.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    G["old"] = mod


def _close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def direct_counts(prompts, texts_n, model, seed):
    """group -> event -> list over samples of #unhedged rc claims (parse_claims only)."""
    out = defaultdict(dict)
    for p, samples in zip(prompts, texts_n):
        g = cs.group_name(p, model, seed)
        out[g][p["event_id"]] = [sum(1 for c in (parse_claims(s) or [])
                                     if (c.get("type") or "").strip().lower() == "root_cause_hypothesis" and not c.get("hedged"))
                                 for s in samples]
    return out


def work(job):
    model, seed = job
    t0 = time.time()
    run, backup, prompts, events, windows = G["run"], G["backup"], G["prompts"], G["events"], G["windows"]
    by_pid = {}
    with (run / f"raw_{model}_seed{seed}.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            by_pid[o["pid"]] = o["samples"]
    texts_n = [by_pid[p["pid"]] for p in prompts]
    n_samples = max(len(t) for t in texts_n)
    # score every claim once; cache so the old clustering path sees the identical score dicts
    cache = {}

    def cached_score(c, gold, df, base, tol):
        # identical sample texts may share one parsed claim object across prompts: key by claim AND event window
        key = (id(c), id(df), float(tol))
        r = cache.get(key)
        if r is None:
            r = score_claim(c, gold, df, base, tol)
            cache[key] = r
        return r
    # parse once per sample, keep claim objects alive so id() is stable across the two clustering passes
    parsed = {}

    def cached_parse(text):
        r = parsed.get(id(text))
        if r is None:
            r = parse_claims(text) or []
            parsed[id(text)] = r
        return r
    recs, clustered = cs.score_samples(prompts, texts_n, events, windows, model, seed, n_samples,
                                       score_fn=cached_score, parse_fn=cached_parse)
    old = G["old"]
    ev_by_g = defaultdict(set)
    for p in prompts:
        ev_by_g[cs.group_name(p, model, seed)].add(p["event_id"])
    ev_by_g = {k: sorted(v) for k, v in ev_by_g.items()}
    mrep = old.malformed_report(recs, model, seed)
    new = cs.summarise_clustered(clustered, ev_by_g, mrep["per_group"], n_samples=n_samples)
    # OLD path on the same parsed claims and the same score dicts
    old.parse_claims = cached_parse
    old.score_claim = cached_score
    _recs_o, clustered_o = old.score_samples(prompts, texts_n, events, windows, model, seed, n_samples)
    summ_old = old.summarise_clustered(clustered_o, ev_by_g, mrep["per_group"])
    # reproduction check vs backed-up indep_sum (pre-fix file)
    bk = json.loads((backup / f"indep_sum_{model}_seed{seed}.json").read_text())
    repro_bad = []
    for g in sorted(set(bk) | set(summ_old)):
        for m in CMP_METRICS:
            if m == "abstain_event_rate":
                continue  # the backed-up files predate the item-14 abstain fix (0 by construction); not comparable
            a = (bk.get(g, {}).get(m) or {}).get("mean")
            b = (summ_old.get(g, {}).get(m) or {}).get("mean")
            if not _close(a, b):
                repro_bad.append([g, m, a, b])
        if not _close(bk.get(g, {}).get("aurc"), summ_old.get(g, {}).get("aurc")):
            repro_bad.append([g, "aurc", bk.get(g, {}).get("aurc"), summ_old.get(g, {}).get("aurc")])
    # malformed report must be unchanged (claim-level, independent of clustering)
    bk_m = json.loads((backup / f"malformed_{model}_seed{seed}.json").read_text())
    malformed_same = bk_m["total"] == mrep["total"] and bk_m["scorer_exceptions"] == mrep["scorer_exceptions"]
    # direct cross-check of the fixed per-sample rc metrics
    dc = direct_counts(prompts, texts_n, model, seed)
    xbad = []
    direct_tot = {}
    for g, evs in dc.items():
        pe = new[g]["per_event"]
        tot_unh = sum(sum(v) for v in evs.values())
        n_ev_any = sum(1 for v in evs.values() if any(x > 0 for x in v))
        direct_tot[g] = {"unhedged_rc_claims": tot_unh, "events_with_unhedged": n_ev_any, "n_events": len(evs)}
        for e, v in evs.items():
            if not _close(pe[e]["unsupported_root_cause_per_event"], sum(v) / n_samples) or \
               not _close(pe[e]["rc_unhedged_any_event"], float(any(x > 0 for x in v))):
                xbad.append([g, e, sum(v), pe[e]["unsupported_root_cause_per_event"]])
        if not _close(new[g]["unsupported_root_cause_per_event"]["mean"],
                      float(np.mean([sum(v) / n_samples for v in evs.values()]))):
            xbad.append([g, "group_mean"])
    # abstention vs abstain_recount.json (item 14 recount; same parser + definition)
    ab_bad = []
    arf = run / "abstain_recount.json"
    if arf.exists():
        arc = json.loads(arf.read_text())["groups"]
        for g in new:
            if g in arc:
                for e, v in arc[g]["per_event"].items():
                    if not _close(new[g]["per_event"][e]["abstain_event_rate"], v) or \
                       not _close(new[g]["per_event"][e]["abstain_sample_frac"], arc[g]["per_event_sample_frac"][e]):
                        ab_bad.append([g, e])
    # comparison table old (pre-fix, recomputed) vs new
    cmp = {}
    for g in sorted(new):
        row = {}
        for m in CMP_METRICS + ("aurc",):
            o = summ_old.get(g, {}).get(m)
            n = new[g].get(m)
            o = o.get("mean") if isinstance(o, dict) else o
            n = n.get("mean") if isinstance(n, dict) else n
            row[m] = {"old": o, "new": n, "diff": None if (o is None or n is None) else n - o}
        row["n_clustered_eligible"] = {"old": summ_old.get(g, {}).get("n_clustered_eligible"), "new": new[g]["n_clustered_eligible"]}
        for m in cs.SAMPLE_METRICS + ("rc_unsup_clustered_per_event",):
            row.setdefault(m, {})["new"] = new[g][m]["mean"]
        cmp[g] = row
    # cross-event cluster census in the old path
    census = {}
    for g, keys in clustered_o.items():
        c = defaultdict(lambda: [0, 0])
        for k, items in keys.items():
            nev = len({it["event_id"] for it in items})
            c[k[0]][0] += 1
            c[k[0]][1] += int(nev > 1)
        census[g] = {t: {"keys": v[0], "keys_spanning_gt1_event": v[1]} for t, v in c.items()}
    json.dump(new, open(run / f"indep_sum_{model}_seed{seed}.json", "w"), indent=1, default=str)
    json.dump(mrep, open(run / f"malformed_{model}_seed{seed}.json", "w"), indent=1, default=str)
    res = {"model": model, "seed": seed, "n_samples": n_samples, "n_claims": len(recs),
           "old_reproduces_backup": not repro_bad, "repro_mismatches": repro_bad[:50], "n_repro_mismatches": len(repro_bad),
           "malformed_unchanged": malformed_same, "direct_crosscheck_ok": not xbad, "direct_mismatches": xbad[:50],
           "abstain_matches_recount": (not ab_bad) if arf.exists() else None, "abstain_mismatches": ab_bad[:20],
           "direct_rc_totals": direct_tot, "old_vs_new": cmp, "old_cluster_census": census, "wall_s": time.time() - t0}
    out = backup / "compare"
    out.mkdir(exist_ok=True)
    json.dump(res, open(out / f"{model}_seed{seed}.json", "w"), indent=1, default=str)
    return {k: res[k] for k in ("model", "seed", "n_claims", "old_reproduces_backup", "n_repro_mismatches", "malformed_unchanged",
                                "direct_crosscheck_ok", "abstain_matches_recount", "wall_s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--reuse-run", required=True)
    ap.add_argument("--backup-dir", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    assert args.workers <= 6
    run, backup = Path(args.run), Path(args.backup_dir)
    jobs = []
    for f in sorted(run.glob("raw_*_seed*.jsonl")):
        m = re.match(r"raw_(.+)_seed(\d+)\.jsonl$", f.name)
        model, seed = m.group(1), int(m.group(2))
        if args.models and model not in args.models:
            continue
        if args.seeds is not None and seed not in args.seeds:
            continue
        for need in (f"indep_sum_{model}_seed{seed}.json", f"malformed_{model}_seed{seed}.json"):
            assert (backup / need).exists(), f"back up {need} first"
        jobs.append((model, seed))
    assert (backup / "run_scale_pre_rcfix.py").exists()
    log("jobs", jobs)
    with Pool(min(args.workers, len(jobs)), initializer=_init, initargs=(str(run), args.reuse_run, str(backup))) as pool:
        for r in pool.imap_unordered(work, jobs):
            log(json.dumps(r))
    if not args.models and args.seeds is None:
        write_run_summary(run, backup)


def write_run_summary(run: Path, backup: Path):
    """Rebuild <run>/indep_scores.json + SUMMARY.md from the rescored indep_sum/malformed files (same layout as run_scale.main);
    gpu log / n_prompts / sampling settings are copied from the backed-up indep_scores.json."""
    from indep_score import fmt_ci
    old = json.loads((backup / "indep_scores.json").read_text())
    all_summ = {}
    for f in sorted(run.glob("indep_sum_*_seed*.json")):
        all_summ.update(json.loads(f.read_text()))
    by_model_seed, by_model = {}, defaultdict(lambda: defaultdict(int))
    for mf in sorted(run.glob("malformed_*_seed*.json")):
        mr = json.loads(mf.read_text())
        by_model_seed[f"{mr['model']}|seed{mr['seed']}"] = dict(mr["total"], scorer_exceptions=mr["scorer_exceptions"])
        for k in ("total", "unparseable", "out_of_range", "unsliceable", "missing_time", "n_observation_claims"):
            by_model[mr["model"]][k] += mr["total"][k]
        by_model[mr["model"]]["scorer_exceptions"] += mr["scorer_exceptions"]
    by_model = {k: dict(v, rate_per_observation_claim=(v["total"] / v["n_observation_claims"] if v["n_observation_claims"] else None))
                for k, v in by_model.items()}
    out = {"by_group": all_summ, "gpu": old.get("gpu"), "n_prompts": old.get("n_prompts"), "n_samples": old.get("n_samples"),
           "temperature": old.get("temperature"), "seeds": old.get("seeds"), "malformed_by_model_seed": by_model_seed,
           "malformed_by_model": by_model, "rescored": "clustered_score rcfix (PREREG_DEVIATIONS item 15), src/rescore_rcfix.py"}
    json.dump(out, open(run / "indep_scores.json", "w"), indent=1, default=str)
    lines = [f"# {run.name} independent + self-consistency (RESCORED with the item-15 clustering fix; pre-fix: backup_pre_rcfix/SUMMARY.md)", "",
             f"n_prompts={old.get('n_prompts')} n_samples={old.get('n_samples')} T={old.get('temperature')} seeds={old.get('seeds')}", "",
             "rc_unsup/ev = unhedged root-cause claims per sample, averaged over the samples and the events; abst_smp = share of samples "
             "with an abstain claim; malformed = observation claims (all samples) with unparseable / out-of-range / unsliceable windows, "
             "scored as unsupported (incorrect), never excluded.", "",
             "| group | n_ev | claim_prec | ch_acc | IoU | dir_acc | AURC | rc_unsup/ev | rc_unh_any_ev | abst_smp | abstain_ev | malformed (unp/oor/uns) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, s_ in all_summ.items():
        mc = s_.get("malformed_citations") or {}
        au = "-" if s_["aurc"] is None else f"{s_['aurc']:.3f}"
        lines.append(f"| {g} | {s_['n_events']} | {fmt_ci(s_['claim_precision'])} | {fmt_ci(s_['channel_acc'])} | {fmt_ci(s_['iou'])} | "
                     f"{fmt_ci(s_['direction_acc'])} | {au} | {fmt_ci(s_['unsupported_root_cause_per_event'])} | "
                     f"{fmt_ci(s_['rc_unhedged_any_event'])} | {fmt_ci(s_['abstain_sample_frac'])} | {fmt_ci(s_['abstain_event_rate'])} | "
                     f"{mc.get('total', 0)} ({mc.get('unparseable', 0)}/{mc.get('out_of_range', 0)}/{mc.get('unsliceable', 0)}) |")
    lines += ["", "## Malformed citations per model (sum over seeds; unchanged by the item-15 fix)", "",
              "| model | obs claims | malformed | rate | unparseable | out_of_range | unsliceable |", "|---|---|---|---|---|---|---|"]
    for k, v in by_model.items():
        rate = "-" if v["rate_per_observation_claim"] is None else f"{v['rate_per_observation_claim']:.4f}"
        lines.append(f"| {k} | {v['n_observation_claims']} | {v['total']} | {rate} | {v['unparseable']} | {v['out_of_range']} | {v['unsliceable']} |")
    (run / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    log("wrote", run / "indep_scores.json", run / "SUMMARY.md")


if __name__ == "__main__":
    main()
