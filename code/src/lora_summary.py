"""Item 4: compare LoRA-SFT models (runs/<ts>_lora) with the prompting-only base models from the scale run,
condition by condition (cond|det|perturb), with t-CIs over seeds and paired event-bootstrap CIs on the difference.

usage: python src/lora_summary.py --lora-run runs/<ts>_lora --base-run runs/20261115_055836_scale \
         --pairs Qwen2.5-7B-Instruct-lora-sft:Qwen2.5-7B-Instruct [more lora:base pairs]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aggregate_seeds import aggregate, t_ci, fmt, METRICS, SHORT  # noqa: E402
from indep_score import N_BOOT, BOOT_SEED  # noqa: E402
from eval_health import model_seed_health, summarize_health, train_health, fmt_health, fmt_train  # noqa: E402


def load_per_event(run_dir: Path, model: str):
    """seed -> group -> {event_id: {metric: v}}"""
    out = {}
    for f in sorted(run_dir.glob(f"indep_sum_{model}_seed*.json")):
        seed = int(f.name.rsplit("_seed", 1)[1][:-5])
        d = json.loads(f.read_text())
        out[seed] = {g: s.get("per_event") for g, s in d.items()}
    return out


def paired_boot(pe_l, pe_b, metric):
    """pe_*: list over seeds of {eid: {metric: v}}. Paired per event (seed-averaged), bootstrap over events."""
    if not pe_l or not pe_b or any(x is None for x in pe_l) or any(x is None for x in pe_b):
        return None
    def avg(pes):
        acc = defaultdict(list)
        for pe in pes:
            for eid, d in pe.items():
                v = d.get(metric)
                if v is not None and np.isfinite(v):
                    acc[eid].append(float(v))
        return {e: float(np.mean(v)) for e, v in acc.items() if v}
    a, b = avg(pe_l), avg(pe_b)
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = np.array([a[e] - b[e] for e in common])
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)), "n": len(common)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-run", required=True)
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="lora_model:base_model")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lr, br = Path(args.lora_run), Path(args.base_run)
    agg_l, agg_b = aggregate(lr), aggregate(br)
    res = {"lora_run": lr.name, "base_run": br.name, "pairs": {}}
    L = [f"# Item 4 LoRA SFT vs prompting-only ({lr.name} vs {br.name})", "",
         "LoRA trained on TRAIN-split programmatic targets (PREREG_DEVIATIONS item 12); evaluated on the same DEV prompts as the "
         "scale run (table_cite +/- abstain, three detectors, REMOVE/CONTRADICT), n=8 T=0.7, seeds 0-2, independent scorer.",
         "CIs: t = 95% t-interval over per-seed means; paired = 95% event-bootstrap of the seed-averaged per-event difference "
         "(LoRA - base) on common events (2000 resamples, seed 0).", ""]
    for pair in args.pairs:
        lm, bm = pair.split(":")
        pe_l_all, pe_b_all = load_per_event(lr, lm), load_per_event(br, bm)
        keys = sorted(k for k, e in agg_l["conditions"].items() if e["model"] == lm)
        # health of eval files and of training: never call present-but-empty files "missing"/"skipped"
        eh_seed = model_seed_health(lr, lm, scan=True)
        eh = summarize_health(eh_seed)
        th = train_health(lr / f"lora_{bm}")
        if not keys:
            if eh["status"] == "missing":
                L += [f"## {lm}: eval files MISSING in {lr.name} (not run or not finished)", "",
                      f"Training: {fmt_train(th)}", ""]
                status = "missing"
            else:
                failed = (th or {}).get("diverged")
                L += [f"## {lm}: FAILED -- " + ("LoRA training diverged to NaN; " if failed else "") +
                      f"eval outputs present but contain 0 scoreable claims", "",
                      f"- Eval: {fmt_health(eh)}.",
                      f"- Training: {fmt_train(th)}.",
                      "- No LoRA-vs-base comparison is possible for this model (nothing to score).", ""]
                for s_, h in sorted(eh_seed.items()):
                    L.append(f"  - seed {s_}: status={h['status']} n_samples={h.get('n_samples')} n_claims={h.get('n_claims')} "
                             f"degenerate={h.get('n_degenerate_samples')} indep_sum groups={h.get('n_scored_groups')} "
                             f"malformed.n_claims={h.get('malformed_n_claims')}")
                L.append("")
                status = "failed_diverged" if failed else "failed_no_claims"
            res["pairs"][pair] = {"status": status, "eval_health": eh, "eval_health_per_seed": eh_seed, "train_health": th}
            continue
        # training info
        tinfo = {}
        ts = lr / f"lora_{bm}" / "train_summary.json"
        if ts.exists():
            t = json.loads(ts.read_text())
            tinfo = {"n_train_examples": t.get("n_train_examples"), "steps": t.get("steps"), "val_loss_history": t.get("val_loss_history"),
                     "train_wall_h": t.get("train_wall_h"), "trainable_params": t.get("trainable_params")}
        sst = lr / "sft" / "sft_stats.json"
        if sst.exists():
            s = json.loads(sst.read_text())
            tinfo["sft_data"] = {k: s.get(k) for k in ("n_items", "n_train", "n_val", "frac_prompts_zero_obs", "mean_obs_claims_per_prompt")}
        L += [f"## {lm} vs {bm}", "", f"- Eval files: {fmt_health(eh)}.", f"- Training: {fmt_train(th)}.", ""]
        if eh["status"] != "ok" or (th or {}).get("diverged"):
            L += ["**WARNING: partial/degenerate eval files or diverged training -- treat the comparison below with caution.**", ""]
        if tinfo:
            L.append(f"Training: {json.dumps(tinfo, default=str)}")
            L.append("")
        L += ["| condition | seeds L/B | metric | LoRA t-CI | base t-CI | diff (L-B) t-CI over seeds | paired event-boot diff |",
              "|---|---|---|---|---|---|---|"]
        pres = {}
        for k in keys:
            e_l = agg_l["conditions"][k]
            cond, det, pt, _ = k.split("|")
            kb = f"{cond}|{det}|{pt}|{bm}"
            e_b = agg_b["conditions"].get(kb)
            rows = {}
            for m in METRICS + ["aurc"]:
                if m == "aurc":
                    ml, mb = e_l["aurc"]["seed_values"], (e_b["aurc"]["seed_values"] if e_b else [])
                    tl, tb = e_l["aurc"]["t"], (e_b["aurc"]["t"] if e_b else None)
                else:
                    ml, mb = e_l["metrics"][m]["seed_means"], (e_b["metrics"][m]["seed_means"] if e_b else [])
                    tl, tb = e_l["metrics"][m]["t"], (e_b["metrics"][m]["t"] if e_b else None)
                dif = t_ci([a - b for a, b in zip(ml, mb) if a is not None and b is not None]) if e_b else None
                pb = None
                if e_b and m != "aurc":
                    gl = [pe_l_all[s].get(f"{k}|seed{s}") for s in e_l["seeds"] if s in pe_l_all]
                    gb = [pe_b_all[s].get(f"{kb}|seed{s}") for s in e_b["seeds"] if s in pe_b_all]
                    pb = paired_boot(gl, gb, m)
                rows[m] = {"lora": tl, "base": tb, "diff_t": dif, "paired": pb}
                L.append(f"| {cond}|{det}|{pt} | {len(e_l['seeds'])}/{len(e_b['seeds']) if e_b else 0} | {SHORT.get(m, m)} | {fmt(tl)} | "
                         f"{fmt(tb) if tb else '-'} | {fmt(dif) if dif else '-'} | {fmt(pb) if pb else '-'} |")
            pres[k] = rows
        L.append("")
        # headline: table_cite+abstain, perturb none, per detector
        L += ["### Headline (table_cite+abstain, perturb=none)", "", "| detector | claim_prec LoRA | claim_prec base | paired diff | rc_unsup/ev LoRA | base | abstain_ev LoRA | base | IoU LoRA | base |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for det in ("oracle", "robust_z", "lstm_telemanom"):
            k = f"table_cite+abstain|{det}|none|{lm}"
            if k not in pres:
                continue
            r = pres[k]
            L.append(f"| {det} | {fmt(r['claim_precision']['lora'])} | {fmt(r['claim_precision']['base'])} | {fmt(r['claim_precision']['paired'])} | "
                     f"{fmt(r['unsupported_root_cause_per_event']['lora'])} | {fmt(r['unsupported_root_cause_per_event']['base'])} | "
                     f"{fmt(r['abstain_event_rate']['lora'])} | {fmt(r['abstain_event_rate']['base'])} | {fmt(r['iou']['lora'])} | {fmt(r['iou']['base'])} |")
        L.append("")
        res["pairs"][pair] = {"status": "ok" if eh["status"] == "ok" else eh["status"], "training": tinfo, "conditions": pres,
                              "eval_health": eh, "eval_health_per_seed": eh_seed, "train_health": th}
    outp = Path(args.out) if args.out else lr / "SUMMARY.md"
    outp.write_text("\n".join(L) + "\n")
    json.dump(res, open(lr / "lora_summary.json", "w"), indent=1, default=str)
    print("\n".join(L[:40]))
    print("wrote", outp)


if __name__ == "__main__":
    main()
