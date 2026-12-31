"""Item 3 scale run: n-sample self-consistency, multiple seeds/models/detectors.

Reuses windows from a prior run (default run 2). DEV by default; the locked test only with --locked-test via src/test_guard.py.
Independent scorer is the error measure. Incremental: skips model×seed whose raw jsonl exists.

usage:
  python src/run_scale.py --config configs/run_scale.yaml --reuse-run runs/20261115_051645_run2_dev --name scale
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from data import Event  # noqa: E402
from detector import robust_z_detect, oracle_detect  # noqa: E402
from evidence import build_evidence, render_table, render_raw_series, perturb_remove, perturb_contradict, rows_to_serialisable  # noqa: E402
from llm_claims import build_prompt, parse_claims, VLLMClaimWriter  # noqa: E402
from indep_score import (  # noqa: E402
    score_claim, norm_channel, _ts, bootstrap_ci, fmt_ci, log, TOL_S, malformed_counter, MALFORMED_KINDS,
)


# _unscoreable / claim_key / safe_claim_key / aurc / rc_curve / score_samples / summarise_clustered live in
# clustered_score.py since the 2026-11-16 clustering fix (PREREG_DEVIATIONS item 15): clusters are per (pid, claim_key),
# i.e. per event x key, instead of per group x key (which merged claims of different events). Re-exported here.
import clustered_score as _cs  # noqa: E402
from clustered_score import (  # noqa: E402,F401
    _unscoreable, claim_key, safe_claim_key, aurc, rc_curve, summarise_clustered, SAMPLE_METRICS,
)


def score_samples(prompts, texts_n, events, windows, model, seed, n_samples):
    """clustered_score.score_samples, scoring through this module's `score_claim` (so it can be swapped in tests/rescoring)."""
    return _cs.score_samples(prompts, texts_n, events, windows, model, seed, n_samples,
                             score_fn=lambda *a, **k: score_claim(*a, **k))


def load_reuse(run_dir: Path):
    events = json.loads((run_dir / "events_used.json").read_text())
    windows = pickle.loads((run_dir / "windows.pkl").read_bytes())
    return events, windows


def parse_det(name: str):
    """Detector label -> (kind, params). 'robust_z', 'robust_z@thr=4', 'lstm_telemanom@smoothing_span=10,p=0.2',
    'lstm_static' (pre-item-16 'lstm_telemanom'), 'oracle'."""
    if "@" not in name:
        return name, {}
    kind, ps = name.split("@", 1)
    params = {}
    for kv in ps.split(","):
        k, v = kv.split("=")
        params[k.strip()] = float(v) if any(ch in v for ch in ".eE") else int(v)
    return kind, params


def build_tables(events, windows, detectors, det_cfg, resid_cache=None):
    from learned_detector import LSTMBank, BANK_V2, lstm_detect, lstm_telemanom_detect
    kinds = {parse_det(d)[0] for d in detectors}
    bank = LSTMBank(path=BANK_V2) if kinds & {"lstm_telemanom", "lstm_static"} else None
    tables = {}
    n_empty = defaultdict(int)
    for ev in events:
        eid = ev["event_id"]
        w = windows[eid]
        df, base = w["df"], w["baseline_end"]
        gold = w.get("gold_in_window") or []
        for det in detectors:
            kind, prm = parse_det(det)
            if kind == "oracle":
                d = oracle_detect(df, base, gold, window=det_cfg.get("window", 31))
            elif kind == "robust_z":
                d = robust_z_detect(df, base, thr=float(prm.get("thr", det_cfg.get("thr", 5.0))), window=det_cfg.get("window", 31),
                                    merge_gap=det_cfg.get("merge_gap", 10), min_len=det_cfg.get("min_len", 2))
            elif kind == "lstm_telemanom":   # faithful Telemanom NDT (PREREG_DEVIATIONS item 16)
                d = lstm_telemanom_detect(df, base, bank, ev.get("mission"), params=prm, resid_cache=resid_cache)
            elif kind == "lstm_static":      # the dev scale run's former "lstm_telemanom" (static threshold)
                d = lstm_detect(df, base, bank, ev.get("mission"),
                                merge_gap=det_cfg.get("merge_gap", 10), min_len=det_cfg.get("min_len", 2))
            else:
                raise ValueError(det)
            rows = build_evidence(df, d, base)
            tables[(eid, det)] = rows
            if not rows:
                n_empty[det] += 1
    log("tables", {k: sum(1 for (e, d) in tables if d == k) for k in detectors}, "empty", dict(n_empty))
    return tables


def build_prompts(events, windows, tables, cfg):
    prompts = []
    pert_cfg = cfg.get("perturbation", {})
    ev_ids = [e["event_id"] for e in events]
    pert_events = set(ev_ids[: pert_cfg.get("n_events", 0)]) if pert_cfg.get("n_events") else set()
    for ev in events:
        eid = ev["event_id"]
        w = windows[eid]
        df = w["df"]
        wdesc = (f"Window: {df.index[0].isoformat()} to {df.index[-1].isoformat()} "
                 f"({len(df)} samples, median spacing {float(pd.Series(df.index).diff().dt.total_seconds().median()):.0f}s). "
                 f"Channels in window: {', '.join(list(df.columns))}. Baseline (pre-event) ends at {w['baseline_end'].isoformat()}.")
        for det in cfg["detectors"]:
            rows = tables[(eid, det)]
            for cond in cfg["conditions"]:
                condition, abstain = cond["condition"], bool(cond["abstain"])
                if condition == "free_text":
                    if det != cfg["detectors"][0]:
                        continue
                    msgs = build_prompt("free_text", abstain, None, render_raw_series(df, cfg.get("raw_points", 40)), wdesc)
                    prompts.append(dict(event_id=eid, det=det, condition=condition, abstain=abstain,
                                        perturb="none", perturbed_ids=[], rows=rows, messages=msgs, tol_s=w["tol_s"]))
                    continue
                if not rows:
                    continue
                msgs = build_prompt("table_cite", abstain, render_table(rows), None, wdesc)
                prompts.append(dict(event_id=eid, det=det, condition=condition, abstain=abstain,
                                    perturb="none", perturbed_ids=[], rows=rows, messages=msgs, tol_s=w["tol_s"]))
                if eid in pert_events and abstain and condition == "table_cite":
                    top = max(rows, key=lambda r: abs(r["peak_z"]))["evidence_id"]
                    cd_top = top
                    if pert_cfg.get("contradict_target", "strongest") == "strongest_directed":
                        directed = [r for r in rows if r["direction"] in ("up", "down")]
                        if directed:
                            cd_top = max(directed, key=lambda r: abs(r["peak_z"]))["evidence_id"]
                    r_rm = perturb_remove(rows, [top])
                    r_cd = perturb_contradict(rows, [cd_top])
                    if r_rm:
                        prompts.append(dict(event_id=eid, det=det, condition=condition, abstain=abstain,
                                            perturb="remove", perturbed_ids=[top], rows=r_rm,
                                            messages=build_prompt("table_cite", abstain, render_table(r_rm), None, wdesc),
                                            tol_s=w["tol_s"]))
                    prompts.append(dict(event_id=eid, det=det, condition=condition, abstain=abstain,
                                        perturb="contradict", perturbed_ids=[cd_top], rows=r_cd,
                                        messages=build_prompt("table_cite", abstain, render_table(r_cd), None, wdesc),
                                        tol_s=w["tol_s"]))
    for i, p in enumerate(prompts):
        p["pid"] = i
    return prompts


def malformed_report(recs, model, seed, n_examples=25):
    """Per model x seed malformed-citation totals (claim level, all samples) + per-group breakdown + examples."""
    by_g = defaultdict(list)
    for r in recs:
        by_g[r["group"]].append(r["score"])
    per_group = {g: malformed_counter(v) for g, v in by_g.items()}
    total = malformed_counter([r["score"] for r in recs])
    ex = []
    for r in recs:
        s = r["score"]
        if s.get("malformed") in MALFORMED_KINDS and len(ex) < n_examples:
            ex.append({"group": r["group"], "event_id": r["event_id"], "pid": r["pid"], "sample": r["sample"],
                       "kind": s["malformed"], "time_status": s.get("time_status"),
                       "t_start": r["claim"].get("t_start"), "t_end": r["claim"].get("t_end"),
                       "channel": r["claim"].get("channel")})
    exc = sum(1 for r in recs if str(r["score"].get("time_status") or "").startswith("scorer_exception"))
    return {"model": model, "seed": seed, "n_claims": len(recs), "total": total, "scorer_exceptions": exc,
            "per_group": per_group, "examples": ex}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--reuse-run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", nargs="*", default=None, help="optional subset of model names")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="resume into an existing run dir (finished model x seed raw files are skipped)")
    ap.add_argument("--locked-test", action="store_true", help="split=test only: verified by src/test_guard.py (TEST_PREREG)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    reuse = Path(args.reuse_run)
    if cfg["split"] == "test":
        # LOCKED TEST: once per frozen protocol. Requires the frozen TEST_PREREG + src manifest, an explicit flag, and
        # in/out dirs inside the single claimed runs/<ts>_test dir. Existing raw files are never regenerated.
        assert args.locked_test, "LOCKED TEST split requires --locked-test"
        assert args.out_dir, "locked test writes only into an explicit --out-dir inside runs/<ts>_test"
        import test_guard
        td = test_guard.assert_in_claimed_test_dir(reuse)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        assert test_guard.assert_in_claimed_test_dir(Path(args.out_dir)) == td, "out-dir must be in the same test dir"
    else:
        assert not args.locked_test, "--locked-test only with split=test"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"{stamp}_{args.name}"
    out.mkdir(parents=True, exist_ok=bool(args.out_dir))
    if args.out_dir and (out / "prompts_index.json").exists():
        import shutil; shutil.copy(out / "prompts_index.json", out / "prompts_index.prev.json")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    events, windows = load_reuse(reuse)
    log(len(events), "events from", reuse)
    if cfg["split"] == "test":
        assert all(e.get("split") == "test" for e in events), "test config but non-test windows"
    else:
        assert not any(e.get("split") == "test" for e in events), "dev config but test windows"
    tables = build_tables(events, windows, cfg["detectors"], cfg.get("detector", {}), resid_cache={})
    json.dump({f"{k[0]}|{k[1]}": rows_to_serialisable(v) for k, v in tables.items()},
              open(out / "evidence_tables.json", "w"), indent=1)
    prompts = build_prompts(events, windows, tables, cfg)
    json.dump([{"pid": p["pid"], "event_id": p["event_id"], "det": p["det"], "condition": p["condition"],
                "abstain": p["abstain"], "perturb": p["perturb"]} for p in prompts],
              open(out / "prompts_index.json", "w"))
    log(len(prompts), "prompts")
    n_samples = int(cfg.get("n_samples", 8))
    temperature = float(cfg.get("temperature", 0.7))
    seeds = args.seeds if args.seeds is not None else list(cfg.get("llm_seeds", [0, 1, 2]))
    models = cfg["models"]
    if args.models:
        models = [m for m in models if m["name"] in args.models]
    all_summ = {}
    malformed_all = {}
    gpu_log = []
    for m in models:
        mpath = str(ROOT / "models" / m["name"])
        if not Path(mpath).exists() or not any(Path(mpath).glob("*.safetensors")):
            log("SKIP missing model", mpath)
            continue
        for seed in seeds:
            raw_f = out / f"raw_{m['name']}_seed{seed}.jsonl"
            if raw_f.exists():
                log("resume skip generate", m["name"], "seed", seed)
                by_pid = {}
                with raw_f.open() as f:
                    for line in f:
                        o = json.loads(line)
                        by_pid[o["pid"]] = o["samples"]
                texts_n = [by_pid[p["pid"]] for p in prompts]
            else:
                t0 = time.time()
                log("loading", mpath, "seed", seed, "n", n_samples, "T", temperature)
                writer = VLLMClaimWriter(
                    mpath, max_model_len=m.get("max_model_len", 8192), gpu_mem=m.get("gpu_mem", 0.90),
                    seed=seed, chat_template_kwargs=m.get("chat_template_kwargs"),
                    max_tokens=m.get("max_tokens", 1024), temperature=temperature, n=n_samples,
                )
                texts_n = writer.generate([p["messages"] for p in prompts])
                wall_h = (time.time() - t0) / 3600
                gpu_log.append({"model": m["name"], "seed": seed, "start": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
                                "end": datetime.now(timezone.utc).isoformat(), "wall_h": wall_h,
                                "n_prompts": len(prompts), "n_samples": n_samples, "temperature": temperature})
                del writer
                import gc, torch
                gc.collect(); torch.cuda.empty_cache()
                with raw_f.open("w") as f:
                    for p, samples in zip(prompts, texts_n):
                        f.write(json.dumps({"pid": p["pid"], "event_id": p["event_id"], "det": p["det"],
                                            "condition": p["condition"], "abstain": p["abstain"],
                                            "perturb": p["perturb"], "seed": seed, "samples": samples}) + "\n")
                with open(ROOT / "H200_HOURS.log", "a") as hf:
                    g = gpu_log[-1]
                    hf.write(f"{g['start']}\t{g['end']}\t{g['wall_h']:.3f}h\t{args.name} {m['name']} seed={seed} n={n_samples} T={temperature} n_prompts={len(prompts)}\n")
                log("generated", m["name"], "seed", seed, f"{wall_h:.3f}h")
            recs, clustered = score_samples(prompts, texts_n, events, windows, m["name"], seed, n_samples)
            ev_by_g = defaultdict(set)
            for p in prompts:
                g = f"{p['condition']}{'+abstain' if p['abstain'] else ''}|{p['det']}|{p['perturb']}|{m['name']}|seed{seed}"
                ev_by_g[g].add(p["event_id"])
            mrep = malformed_report(recs, m["name"], seed)
            summ = summarise_clustered(clustered, {k: sorted(v) for k, v in ev_by_g.items()}, mrep["per_group"], n_samples=n_samples)
            all_summ.update(summ)
            json.dump(summ, open(out / f"indep_sum_{m['name']}_seed{seed}.json", "w"), indent=1, default=str)
            json.dump(mrep, open(out / f"malformed_{m['name']}_seed{seed}.json", "w"), indent=1, default=str)
            malformed_all[(m["name"], seed)] = mrep
            t = mrep["total"]
            log(f"malformed citations {m['name']} seed{seed}: {t['total']} of {t['n_observation_claims']} observation claims "
                f"(unparseable {t['unparseable']}, out_of_range {t['out_of_range']}, unsliceable {t['unsliceable']}; "
                f"scorer exceptions {mrep['scorer_exceptions']})")
    # per-model totals (sum over seeds) -- read back every malformed_*.json in the run dir so resumed runs are complete
    by_model_seed, by_model = {}, defaultdict(lambda: defaultdict(int))
    for mf in sorted(out.glob("malformed_*_seed*.json")):
        mr = json.loads(mf.read_text())
        by_model_seed[f"{mr['model']}|seed{mr['seed']}"] = dict(mr["total"], scorer_exceptions=mr["scorer_exceptions"])
        for k in ("total", "unparseable", "out_of_range", "unsliceable", "missing_time", "n_observation_claims"):
            by_model[mr["model"]][k] += mr["total"][k]
        by_model[mr["model"]]["scorer_exceptions"] += mr["scorer_exceptions"]
    by_model = {k: dict(v, rate_per_observation_claim=(v["total"] / v["n_observation_claims"] if v["n_observation_claims"] else None))
                for k, v in by_model.items()}
    json.dump({"by_group": all_summ, "gpu": gpu_log, "n_prompts": len(prompts), "n_samples": n_samples,
               "temperature": temperature, "seeds": seeds,
               "malformed_by_model_seed": by_model_seed, "malformed_by_model": by_model},
              open(out / "indep_scores.json", "w"), indent=1, default=str)
    # markdown
    lines = [f"# {out.name} independent + self-consistency", "",
             f"n_prompts={len(prompts)} n_samples={n_samples} T={temperature} seeds={seeds}", "",
             "malformed = observation claims (all samples) whose time window is unparseable / out of the event data range / "
             "unsliceable; scored as unsupported (incorrect), never excluded.", "",
             "| group | n_ev | claim_prec | ch_acc | IoU | dir_acc | AURC | rc_unsup/ev | malformed (unp/oor/uns) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for g, s in all_summ.items():
        mc = s.get("malformed_citations") or {}
        lines.append(
            f"| {g} | {s['n_events']} | {fmt_ci(s['claim_precision'])} | {fmt_ci(s['channel_acc'])} | "
            f"{fmt_ci(s['iou'])} | {fmt_ci(s['direction_acc'])} | "
            f"{'-' if s['aurc'] is None else f'{s['aurc']:.3f}'} | {fmt_ci(s['unsupported_root_cause_per_event'])} | "
            f"{mc.get('total', 0)} ({mc.get('unparseable', 0)}/{mc.get('out_of_range', 0)}/{mc.get('unsliceable', 0)}) |"
        )
    lines += ["", "## Malformed citations per model x seed (claim level, all samples)", "",
              "| model | seed | obs claims | malformed | unparseable | out_of_range | unsliceable | missing_time | scorer_exc |",
              "|---|---|---|---|---|---|---|---|---|"]
    for k, v in by_model_seed.items():
        mname, sd = k.split("|seed")
        lines.append(f"| {mname} | {sd} | {v['n_observation_claims']} | {v['total']} | {v['unparseable']} | {v['out_of_range']} | "
                     f"{v['unsliceable']} | {v['missing_time']} | {v['scorer_exceptions']} |")
    lines += ["", "## Malformed citations per model (sum over seeds)", "",
              "| model | obs claims | malformed | rate | unparseable | out_of_range | unsliceable |", "|---|---|---|---|---|---|---|"]
    for k, v in by_model.items():
        rate = "-" if v["rate_per_observation_claim"] is None else f"{v['rate_per_observation_claim']:.4f}"
        lines.append(f"| {k} | {v['n_observation_claims']} | {v['total']} | {rate} | {v['unparseable']} | {v['out_of_range']} | {v['unsliceable']} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    log("done", out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
