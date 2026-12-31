"""Build paper_pkg/ purely from run outputs (no hand-typed numbers). Re-runnable; missing inputs are reported, not invented.

Inputs (auto-discovered, override with flags): latest runs/*_test (TEST verdict, seed_agg, detector eval, ablations),
DEV verdict (runs/*_dev_ndt/dev_verdict.json, else runs/*_dev_rule/dev_verdict.json), runs/*_dev_sens (sensitivity),
runs/*_judge (judge stats), runs/*_ndt_tune, the dev scale run / LoRA v2 run (configs, train summaries), H200_HOURS.log,
PREREG.md / TEST_PREREG.md hashes.

usage: python src/make_paper_pkg.py [--test-dir runs/<ts>_test] [--out paper_pkg]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# reference categorical palette (fixed order; color follows the entity)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COND_ORDER = ["free_text", "free_text+abstain", "table_cite", "table_cite+abstain"]
COND_COLOR = dict(zip(COND_ORDER, SERIES[:4]))
MODEL_ORDER = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct-lora-sft-v2", "Qwen2.5-7B-Instruct-lora-sft-v2",
               "Qwen3-8B", "Qwen2.5-14B-Instruct", "Qwen3-14B", "Qwen2.5-32B-Instruct"]
MODEL_COLOR = dict(zip(MODEL_ORDER, SERIES))
DETS = ["oracle", "robust_z", "lstm_telemanom"]
NOTES = []


def latest(pattern):
    c = sorted((ROOT / "runs").glob(pattern))
    return c[-1] if c else None


def jload(p):
    try:
        return json.loads(Path(p).read_text()) if p and Path(p).exists() else None
    except Exception as e:  # noqa: BLE001
        NOTES.append(f"could not read {p}: {e}")
        return None


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def f3(x):
    return "" if x is None else f"{x:.3f}"


# ------------------------------------------------------------------------------------------------------------ tables
def tex_escape(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def write_table(out_dir, name, header, rows, caption):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{" + "l" * len(header) + "}", r"\toprule",
         " & ".join(tex_escape(h) for h in header) + r" \\", r"\midrule"]
    L += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{" + tex_escape(caption) + "}", r"\label{tab:" + name + "}", r"\end{table}"]
    (out_dir / f"{name}.tex").write_text("\n".join(L) + "\n")


def ci3(d):
    if not d or d.get("mean") is None:
        return ""
    if d.get("lo") is None:
        return f"{d['mean']:.3f}"
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def sci3(d):
    if not d or d.get("mean") is None:
        return ""
    return f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def tables_from_verdict(V, tag, tdir):
    if not V:
        NOTES.append(f"{tag} verdict json missing: no {tag} tables")
        return
    rows = []
    for k, e in V["metrics_table"].items():
        if e["perturb"] != "none":
            continue
        g = lambda m: ci3((e.get(m) or {}).get("pooled"))  # noqa: E731
        rows.append([e["model"], e["det"], e["cond"], len(e["seeds"]), g("claim_precision"), g("unsupported_root_cause_per_event"),
                     g("abstain_sample_frac"), g("channel_acc"), g("iou"), g("direction_acc"), f3((e.get("aurc") or {}).get("mean")),
                     f3(e.get("malformed_rate"))])
    rows.sort(key=lambda r: (MODEL_ORDER.index(r[0]) if r[0] in MODEL_ORDER else 99, DETS.index(r[1]) if r[1] in DETS else 9,
                             COND_ORDER.index(r[2]) if r[2] in COND_ORDER else 9))
    write_table(tdir, f"main_{tag.lower()}", ["model", "detector", "condition", "seeds", "claim precision", "unsupported rc / event",
                                              "abstain share (samples)", "channel acc", "IoU", "direction acc", "AURC", "malformed rate"],
                rows, f"{tag}: per model x detector x condition (perturb none); pooled event-bootstrap mean [95% CI] over 3 seeds; "
                      "AURC mean over seeds.")
    H = V["holm"]["primary_rule_all_cells"]
    rows = []
    for k, c in V["cells"].items():
        if not c.get("available"):
            rows.append([c["model"], c["role"], c["det"], "missing", "", "", "", "", ""])
            continue
        rows.append([c["model"], c["role"], c["det"], sci3(c.get("diff_all")), "PASS" if c["pass"] else "FAIL",
                     f3(c.get("p_one_sided")), f3(H.get(k, {}).get("p_holm")), sci3(c.get("diff_esa_adb")), sci3(c.get("diff_synthetic"))])
    write_table(tdir, f"primary_rule_{tag.lower()}", ["model", "role", "detector", "prec diff tc+abs - free_text [95% CI]", "rule",
                                                      "p (1-sided)", "Holm p", "ESA only", "synthetic only"], rows,
                f"{tag}: primary rule cells (LB of paired event-bootstrap CI > 0). Line verdict: {V['line_verdict']['primary']['verdict']}.")
    rows = []
    for k, c in V["lora_vs_prompted"].items():
        if c.get("available"):
            rows.append([c["lora"], c["det"], sci3(c["diff"]), "PASS" if c["pass"] else "FAIL",
                         sci3(c.get("diff_unsupported_root_cause_per_event")), sci3(c.get("diff_abstain_sample_frac")),
                         sci3(c.get("diff_channel_acc")), sci3(c.get("diff_iou"))])
    write_table(tdir, f"lora_vs_prompted_{tag.lower()}", ["LoRA v2", "detector", "claim prec diff", "rule", "rc_unsup diff",
                                                          "abstain smp diff", "channel acc diff", "IoU diff"], rows,
                f"{tag}: LoRA v2 table_cite+abstain minus prompted table_cite+abstain (paired event bootstrap).")
    rows = [[k.split("|")[0], k.split("|")[1], f3(c.get("free_text_rc_unsup_per_event")), sci3(c.get("diff_tcabs_minus_ft")), c["status"]]
            for k, c in V["rc_reduction"].items()]
    write_table(tdir, f"rc_reduction_{tag.lower()}", ["model", "detector", "free_text rc_unsup/ev", "diff tc+abs - free_text", "status"],
                rows, f"{tag}: unsupported root-cause claims per event per sample; scored only where free_text > 0.")
    rows = [[d, v["verdict"], ", ".join(m for m, x in v["per_model"].items() if x.get("available") and not (x["precision_ok"] and x["rc_ok"]))]
            for d, v in V["original_rule"].items()]
    write_table(tdir, f"original_rule_{tag.lower()}", ["detector", "original dev rule verdict", "models failing"], rows,
                f"{tag}: original dev kill-test rule (precision AND rc reduction for every prompted model).")


# ------------------------------------------------------------------------------------------------------------ figures
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200})
    return plt


def save(fig, fdir, name):
    fdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fdir / f"{name}.png", bbox_inches="tight")
    fig.savefig(fdir / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_risk_coverage(V, tag, fdir):
    if not V:
        return
    plt = mpl()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, det in zip(axes, DETS):
        for m in MODEL_ORDER:
            e = V["metrics_table"].get(f"table_cite+abstain|{det}|none|{m}")
            if e and e.get("risk_coverage_avg"):
                pts = sorted(e["risk_coverage_avg"], key=lambda p: p["coverage"])
                ax.plot([p["coverage"] for p in pts], [p["risk"] for p in pts], color=MODEL_COLOR[m], label=m)
        for m in MODEL_ORDER[:2]:
            e = V["metrics_table"].get(f"free_text|oracle|none|{m}")
            if e and e.get("risk_coverage_avg"):
                pts = sorted(e["risk_coverage_avg"], key=lambda p: p["coverage"])
                ax.plot([p["coverage"] for p in pts], [p["risk"] for p in pts], color=MODEL_COLOR[m], ls="--", lw=1.2,
                        label=f"{m} free_text")
        ax.set_title(det, color=INK)
        ax.set_xlabel("coverage (agreement-ranked)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("risk = 1 - fully correct")
    h, lab = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        hh, ll = ax.get_legend_handles_labels()
        for a, b in zip(hh, ll):
            if b not in lab:
                h.append(a); lab.append(b)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"{tag}: risk-coverage, table_cite+abstain (solid) vs free_text (dashed)", fontsize=9, color=INK)
    save(fig, fdir, f"risk_coverage_{tag.lower()}")


def fig_dot(V, tag, fdir, metric, ylabel, name, conds=COND_ORDER):
    if not V:
        return
    plt = mpl()
    models = [m for m in MODEL_ORDER if any(e["model"] == m for e in V["metrics_table"].values())]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, det in zip(axes, DETS):
        for ci, cond in enumerate(conds):
            xs, ys, lo, hi = [], [], [], []
            for mi, m in enumerate(models):
                dd = "oracle" if cond.startswith("free_text") else det
                e = V["metrics_table"].get(f"{cond}|{dd}|none|{m}")
                p = ((e or {}).get(metric) or {}).get("pooled") or {}
                if p.get("mean") is None:
                    continue
                xs.append(mi + (ci - 1.5) * 0.18); ys.append(p["mean"]); lo.append(p["mean"] - p["lo"]); hi.append(p["hi"] - p["mean"])
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=4, color=COND_COLOR[cond], ecolor=COND_COLOR[cond], elinewidth=1.2,
                            capsize=0, label=cond)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace("-Instruct", "").replace("-lora-sft-v2", "+LoRA") for m in models], rotation=45, ha="right", fontsize=7)
        ax.set_title(det, color=INK)
    axes[0].set_ylabel(ylabel)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    save(fig, fdir, name)


def fig_sensitivity(S, fdir):
    if not S:
        return
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, kind in zip(axes, ["robust_z", "lstm_telemanom"]):
        rows = [r for r in S if r["kind"] == kind]
        settings = sorted({r["setting"] for r in rows}, key=lambda s: [x["order"] for x in rows if x["setting"] == s][0])
        for m in MODEL_ORDER:
            rr = [next((r for r in rows if r["setting"] == s and r["model"] == m), None) for s in settings]
            if not any(rr):
                continue
            xs = [i for i, r in enumerate(rr) if r and r["claim_precision"] is not None]
            ax.errorbar(xs, [rr[i]["claim_precision"] for i in xs],
                        yerr=[[rr[i]["claim_precision"] - rr[i]["cp_lo"] for i in xs], [rr[i]["cp_hi"] - rr[i]["claim_precision"] for i in xs]],
                        color=MODEL_COLOR[m], marker="o", ms=4, capsize=0, label=m + " claim precision")
        f1 = [next((r["det_f1"] for r in rows if r["setting"] == s), None) for s in settings]
        fx = [i for i, v in enumerate(f1) if v is not None]
        ax.plot(fx, [f1[i] for i in fx], color=INK2, ls=":", marker="s", ms=4, lw=1.2, label="detector F1 (interval)")
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels([s.split("@")[1] if "@" in s else "default" for s in settings], rotation=30, ha="right", fontsize=7)
        ax.set_title(kind, color=INK)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("value (DEV)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.08))
    save(fig, fdir, "sensitivity_dev")


def fig_confusion(J, name, fdir):
    if not J or not (J.get("vs_verifier") or {}).get("n"):
        return
    plt = mpl()
    labs = ["supported", "partially", "not_supported", "uncitable"]
    c = J["vs_verifier"]["confusion"]
    M = np.array([[c[l]["ref_pass"], c[l]["ref_fail"]] for l in labs], dtype=float)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#f2f6fc", "#2a78d6", "#0d3a73"])
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.grid(False)
    im = ax.imshow(M, cmap=cmap)
    for i in range(4):
        for j in range(2):
            ax.text(j, i, int(M[i, j]), ha="center", va="center", color="white" if M[i, j] > M.max() * 0.55 else INK, fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["verifier pass", "verifier fail"])
    ax.set_yticks(range(4)); ax.set_yticklabels(labs)
    k = J["vs_verifier"]
    ax.set_title(f"judge vs verifier (n={k['n']}, kappa={k['kappa']:.2f})", fontsize=8, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, fdir, name)


# ------------------------------------------------------------------------------------------------------------ sensitivity
def sensitivity_rows(sens_dir):
    if not sens_dir:
        return None
    agg = jload(sens_dir / "seed_agg.json")
    det = jload(sens_dir / "detector_eval_sens.json")
    cfg = yaml.safe_load((sens_dir / "config.yaml").read_text()) if (sens_dir / "config.yaml").exists() else {}
    if not agg:
        NOTES.append(f"sensitivity seed_agg missing in {sens_dir}")
        return None
    order = {d: i for i, d in enumerate(cfg.get("detectors", []))}
    rows = []
    for k, e in agg["conditions"].items():
        if e["cond"] != "table_cite+abstain" or e["perturb"] != "none":
            continue
        cp = e["metrics"]["claim_precision"]["pooled"] or {}
        dm = ((det or {}).get("by_det", {}).get(e["det"]) or {}).get("all") or {}
        g = lambda m: ((e["metrics"].get(m) or {}).get("pooled") or {}).get("mean")  # noqa: E731
        rows.append({"model": e["model"], "setting": e["det"], "kind": e["det"].split("@")[0], "order": order.get(e["det"], 99),
                     "seeds": len(e["seeds"]), "claim_precision": cp.get("mean"), "cp_lo": cp.get("lo"), "cp_hi": cp.get("hi"),
                     "channel_acc": g("channel_acc"), "iou": g("iou"), "abstain_sample_frac": g("abstain_sample_frac"),
                     "n_events": e["n_events"], "det_precision": dm.get("precision"), "det_recall": dm.get("recall"),
                     "det_f1": dm.get("f1"), "det_event_recall": dm.get("event_recall"), "rows_per_window": dm.get("mean_det_per_window")})
    rows.sort(key=lambda r: (r["order"], MODEL_ORDER.index(r["model"]) if r["model"] in MODEL_ORDER else 99))
    return rows


# ------------------------------------------------------------------------------------------------------------ h200
def h200(since=None):
    tot, n, tot_since, n_since, lines = 0.0, 0, 0.0, 0, []
    for line in (ROOT / "H200_HOURS.log").read_text().splitlines():
        m = re.search(r"\t([0-9.]+)h\t", line)
        if not m:
            continue
        h = float(m.group(1)); tot += h; n += 1
        st = line.split("\t")[0]
        if since and st >= since:
            tot_since += h; n_since += 1; lines.append(line)
    return {"total_h": tot, "n_jobs": n, "since": since, "since_h": tot_since, "n_since": n_since, "lines_since": lines}


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--test-verdict", default=None, help="default <test-dir>/test_verdict.json")
    ap.add_argument("--dev-verdict", default=None)
    ap.add_argument("--sens-dir", default=None)
    ap.add_argument("--judge-dir", default=None)
    ap.add_argument("--since", default="2026-11-18T20:00:00", help="H200 hours of 'this run' = jobs started at/after this UTC time")
    ap.add_argument("--out", default=str(ROOT / "paper_pkg"))
    args = ap.parse_args()
    out = Path(args.out)
    tdir, fdir = out / "tables", out / "figures"
    for d in (tdir, fdir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()
    test_dir = Path(args.test_dir) if args.test_dir else latest("*_test")
    TV = jload(Path(args.test_verdict)) if args.test_verdict else (jload(test_dir / "test_verdict.json") if test_dir else None)
    dv_path = Path(args.dev_verdict) if args.dev_verdict else (latest("*_dev_ndt") / "dev_verdict.json" if latest("*_dev_ndt") else None)
    if dv_path is None or not dv_path.exists():
        alt = latest("*_dev_rule")
        dv_path = alt / "dev_verdict.json" if alt else None
    DV = jload(dv_path)
    sens_dir = Path(args.sens_dir) if args.sens_dir else latest("*_dev_sens")
    judge_dir = Path(args.judge_dir) if args.judge_dir else latest("*_judge")
    ndt_tune = latest("*_ndt_tune")
    src = {"test_dir": str(test_dir), "dev_verdict": str(dv_path), "sens_dir": str(sens_dir), "judge_dir": str(judge_dir),
           "ndt_tune": str(ndt_tune)}

    # ---------------- tables
    tables_from_verdict(TV, "TEST", tdir)
    tables_from_verdict(DV, "DEV", tdir)
    # dev vs test side-by-side
    if TV and DV:
        rows = []
        for m in MODEL_ORDER:
            for det in DETS:
                for cond in ("free_text", "table_cite+abstain"):
                    dd = "oracle" if cond == "free_text" else det
                    if cond == "free_text" and det != "oracle":
                        continue
                    k = f"{cond}|{dd}|none|{m}"
                    a, b = DV["metrics_table"].get(k), TV["metrics_table"].get(k)
                    if not (a or b):
                        continue
                    g = lambda e, mt: ci3(((e or {}).get(mt) or {}).get("pooled"))  # noqa: E731
                    rows.append([m, dd, cond, g(a, "claim_precision"), g(b, "claim_precision"),
                                 g(a, "unsupported_root_cause_per_event"), g(b, "unsupported_root_cause_per_event"),
                                 g(a, "channel_acc"), g(b, "channel_acc")])
        write_table(tdir, "dev_vs_test", ["model", "detector", "condition", "DEV claim prec", "TEST claim prec", "DEV rc_unsup/ev",
                                          "TEST rc_unsup/ev", "DEV channel acc", "TEST channel acc"], rows,
                    "DEV vs TEST side by side (pooled event bootstrap, 3 seeds). DEV lstm_telemanom = faithful NDT re-run (item 16).")
    # ablations
    for tag, p in (("DEV", latest("*_dev_ablations")), ("TEST", test_dir)):
        A = jload(p / f"ablations_{tag.lower()}.json") if p else None
        if not A:
            NOTES.append(f"ablations {tag} missing")
            continue
        rows = []
        for k, c in A["cells"].items():
            for con, v in c["contrasts"].items():
                rows.append([c["model"], c["det"], con, sci3(v.get("claim_precision")), sci3(v.get("unsupported_root_cause_per_event")),
                             sci3(v.get("abstain_sample_frac")), sci3(v.get("claims_per_event"))])
        write_table(tdir, f"ablations_{tag.lower()}", ["model", "detector", "contrast", "claim prec", "rc_unsup/ev", "abstain smp",
                                                       "claims/event"], rows,
                    f"{tag} ablations: neither=free_text, abstain-only=free_text+abstain, citation-only=table_cite, both=table_cite+abstain; "
                    "paired event bootstrap 95% CI.")
    # sensitivity
    S = sensitivity_rows(sens_dir)
    if S:
        write_table(tdir, "sensitivity_dev", ["model", "detector setting", "seeds", "claim precision", "channel acc", "IoU", "abstain smp",
                                              "det precision", "det recall", "det F1", "det event recall", "rows/window"],
                    [[r["model"], r["setting"], r["seeds"], ci3({"mean": r["claim_precision"], "lo": r["cp_lo"], "hi": r["cp_hi"]}),
                      f3(r["channel_acc"]), f3(r["iou"]), f3(r["abstain_sample_frac"]), f3(r["det_precision"]), f3(r["det_recall"]),
                      f3(r["det_f1"]), f3(r["det_event_recall"]), f3(r["rows_per_window"])] for r in S],
                    "DEV detector sensitivity (table_cite+abstain, perturb none).")
    else:
        NOTES.append("sensitivity results missing")
    # detector eval (dev + test)
    for tag, p in (("DEV", sens_dir / "detector_eval_main.json" if sens_dir else None),
                   ("TEST", test_dir / "detector_eval_test.json" if test_dir else None)):
        D = jload(p)
        if not D:
            NOTES.append(f"detector eval {tag} missing")
            continue
        rows = [[det, sub, f3(a["precision"]), f3(a["recall"]), f3(a["f1"]), f3(a["event_recall"]), f3(a["mean_det_per_window"]),
                 f"{a['windows_with_rows']}/{a['n_windows']}"] for det, bd in D["by_det"].items() for sub, a in bd.items()]
        write_table(tdir, f"detector_eval_{tag.lower()}", ["detector", "subset", "P", "R", "F1", "event recall", "rows/window",
                                                           "windows with rows"], rows, f"{tag} detector interval metrics vs window gold.")
    # judge
    J = {}
    if judge_dir:
        for tag in ("dev", "test"):
            J[tag] = jload(judge_dir / f"{tag}_judged_stats.json")
        rows = []
        for tag, j in J.items():
            if not j:
                NOTES.append(f"judge {tag} stats missing")
                continue
            for ref in ("vs_verifier", "vs_indep_scorer"):
                b = j.get(ref) or {}
                if b.get("n"):
                    rows.append([tag.upper(), ref, b["n"], ci3({"mean": b["agreement"], "lo": b["agreement_ci"][0], "hi": b["agreement_ci"][1]}),
                                 ci3({"mean": b["kappa"], "lo": b["kappa_ci"][0], "hi": b["kappa_ci"][1]}),
                                 f3(b["judge_supported_rate_ref_pass"]), f3(b["judge_supported_rate_ref_fail"]), j["n_unparsed"]])
        if rows:
            write_table(tdir, "judge_agreement", ["split", "reference", "n", "% agreement [95% CI]", "Cohen kappa [95% CI]",
                                                  "judge supported | ref pass", "judge supported | ref fail", "judge unparsed"], rows,
                        "LLM-judge (local, T=0) vs deterministic verifier and vs independent scorer; binary = judge 'supported'.")
    else:
        NOTES.append("judge dir missing")

    # ---------------- figures
    try:
        fig_risk_coverage(TV, "TEST", fdir)
        fig_risk_coverage(DV, "DEV", fdir)
        fig_dot(TV, "TEST", fdir, "claim_precision", "claim precision (TEST)", "claim_precision_test")
        fig_dot(DV, "DEV", fdir, "claim_precision", "claim precision (DEV)", "claim_precision_dev")
        fig_dot(TV, "TEST", fdir, "unsupported_root_cause_per_event", "unhedged rc claims / event / sample (TEST)", "rc_unsup_test")
        fig_dot(DV, "DEV", fdir, "unsupported_root_cause_per_event", "unhedged rc claims / event / sample (DEV)", "rc_unsup_dev")
        fig_sensitivity(S, fdir)
        for tag, j in J.items():
            fig_confusion(j, f"judge_confusion_{tag}", fdir)
    except Exception as e:  # noqa: BLE001
        NOTES.append(f"figure error: {type(e).__name__}: {e}")

    # ---------------- hashes / hours
    tp = ROOT / "TEST_PREREG.md"
    (out / "PREREG_HASH.txt").write_text(
        f"TEST_PREREG.md sha256 {sha256(tp) if tp.exists() else 'MISSING'} (frozen value in TEST_PREREG.sha256: "
        f"{(ROOT / 'TEST_PREREG.sha256').read_text().split()[0] if (ROOT / 'TEST_PREREG.sha256').exists() else 'MISSING'})\n"
        f"PREREG.md sha256 {sha256(ROOT / 'PREREG.md')} (frozen value in PREREG.sha256: "
        f"{[l.split()[0] for l in (ROOT / 'PREREG.sha256').read_text().splitlines() if l.strip().endswith('PREREG.md')][0]})\n")
    since = args.since
    st = jload(test_dir / "TEST_STARTED") if test_dir else None
    HH = h200(since)
    (out / "H200_HOURS.txt").write_text(f"H200 hours, jobs started at/after {since} UTC (this test + extras dispatch): {HH['since_h']:.3f} h "
                                        f"over {HH['n_since']} jobs\nH200 hours, whole project (H200_HOURS.log): {HH['total_h']:.3f} h over "
                                        f"{HH['n_jobs']} jobs\n\n" + "\n".join(HH["lines_since"]) + "\n")

    # ---------------- METHODS.md / RESULTS.md
    write_methods(out, TV, DV, test_dir, sens_dir, judge_dir, ndt_tune)
    write_results(out, TV, DV, S, J, test_dir, HH, src, st)

    # ---------------- manifest
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.txt")
    (out / "MANIFEST.txt").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print("paper_pkg written:", out, "files:", len(files), "notes:", NOTES)


def write_methods(out, TV, DV, test_dir, sens_dir, judge_dir, ndt_tune):
    from learned_detector import NDT_DEFAULTS
    scfg = yaml.safe_load((ROOT / "configs" / "run_scale.yaml").read_text())
    tw = yaml.safe_load((ROOT / "configs" / "test_windows.yaml").read_text())
    splits = jload(ROOT / "data" / "splits" / "SPLITS.json") or {}
    lora = {}
    for m in ("Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct"):
        ts = jload(ROOT / "runs" / "20261116_082056_lora_v2" / f"lora_{m}" / "train_summary.json")
        if ts:
            lora[m] = ts
    nt = jload(ndt_tune / "ndt_tune.json") if ndt_tune else None
    L = ["# METHODS (generated by src/make_paper_pkg.py from configs and run outputs)", "",
         "## Data and splits", "",
         "ESA-ADB Mission1 and Mission2 (operator-annotated per-channel anomaly intervals; categories Anomaly and Rare Event), plus "
         "AnomLLM synthetic series with injected anomalies. Chronological split per mission (PREREG.md): last 30% of the time span of "
         "event onsets = locked test, the later 25% of the rest = dev, rest = train.", "",
         "| mission | cut_dev | cut_test | n_train | n_dev | n_test | test index sha256 |", "|---|---|---|---|---|---|---|"]
    for m in ("mission1", "mission2"):
        s = splits.get(m, {})
        c = s.get("cuts", {})
        L.append(f"| {m} | {c.get('cut_dev')} | {c.get('cut_test')} | {c.get('n_train')} | {c.get('n_dev')} | {c.get('n_test')} | "
                 f"{s.get('files', {}).get('test', {}).get('sha256')} |")
    syn = [d for d in tw["datasets"] if d["type"] == "synthetic"][0]
    esa = [d for d in tw["datasets"] if d["type"] == "esa"][0]
    L += ["", f"Event windows: earliest gold onset - {esa['pre']} to min(latest gold end + {esa['post']}, onset + {esa['max_window']}), "
          f"{esa['rule']} zero-order hold; up to {esa['n_gold_max']} gold channels (earliest onset first) + {esa['n_distractors']} random "
          f"distractor channels (seed {tw['seed']}); time tolerance {esa['tol_s']} s (ESA) / {syn['tol_s']} s (synthetic). Synthetic: kinds "
          f"{syn['kinds']}, {syn['n_series']} series per kind, dev generator seeds 1000+, test generator seeds {syn['seed']}+ (disjoint "
          "from LSTM-train 5000+ and SFT 7000+). OPSSAT-AD excluded (no pre-event baseline on dev).", "",
          "## Detectors", "",
          "- oracle: gold intervals of the window channels.",
          f"- robust_z: robust z of rolling-median residual / level shift vs the pre-event baseline, |z| > {scfg['detector']['thr']}, "
          f"merge gap {scfg['detector']['merge_gap']}, min length {scfg['detector']['min_len']}, <= 3 intervals per channel.",
          "- lstm_telemanom (faithful Telemanom NDT, PREREG_DEVIATIONS item 16): per-channel 2-layer LSTM 1-step forecaster (hidden 64, "
          "history 64) trained on TRAIN telemetry only (t < cut_dev, train anomaly intervals masked); errors EWMA-smoothed, dynamic "
          "threshold epsilon = mean + z*std chosen by the Telemanom objective, error buffer and pruning; parameters "
          f"{json.dumps(NDT_DEFAULTS)}" + (f"; smoothing_span/error_buffer chosen on DEV windows by max interval F1 ({nt['chosen']})" if nt else "")
          + ". The dev scale run's former static-threshold variant is reported as lstm_static.", "",
          "## Evidence table, claims, verifier", "",
          "Rows: evidence_id, channel, t_start, t_end, duration_s, direction (up/down/mixed), peak_z, mean_shift_z, onset_lag_s. Claims "
          "(JSON): typed observation / temporal_relation / root_cause_hypothesis / abstain with evidence_ids, channel, times, direction, "
          "magnitude_z, ordering, confidence, hedged. Deterministic method verifier (src/verifier.py): BAD_ID, NO_CITATION, CHANNEL_MISMATCH, "
          "TIME_OUTSIDE (+- tolerance), DIRECTION_MISMATCH, MAGNITUDE_OFF (outside 0.5-2x |peak_z|), ORDERING_WRONG/UNCITED, "
          "ROOT_CAUSE_UNSUPPORTED unless hedged with confidence <= 0.3. Primary metrics come from the INDEPENDENT scorer "
          "(src/indep_score.py, gold labels + raw signal only; PREREG_DEVIATIONS items 8, 11, 15).", "",
          "## Models and decoding", "",
          f"vLLM offline, bf16, n={scfg['n_samples']} samples per prompt at T={scfg['temperature']}, seeds {scfg['llm_seeds']}, "
          "max_tokens 1024 (Qwen3: 1536, thinking disabled). Models: " + ", ".join(m["name"] for m in scfg["models"]) +
          " (prompted) and Qwen2.5-3B/7B-Instruct LoRA v2.", ""]
    for m, ts in lora.items():
        a = ts.get("args", {})
        L.append(f"- LoRA v2 {m}: r={a.get('r', a.get('lora_r'))}, alpha={a.get('alpha', a.get('lora_alpha'))}, lr={a.get('lr')}, "
                 f"epochs={a.get('epochs')}, train examples={ts.get('n_train_examples')}, steps={ts.get('steps')}, skipped non-finite "
                 f"steps={ts.get('nonfinite_steps_skipped')}, train wall {ts.get('train_wall_h')} h; TRAIN split only, programmatic "
                 "targets from gold labels (item 12-13).")
    L += ["", "## Metrics (independent scorer; definitions in TEST_PREREG.md)", "",
          "claim precision (event-macro share of eligible clustered claims that are fully correct; clusters = event x claim key over the "
          "8 samples), unsupported root-cause claims per event per sample (item 15), abstain share (samples with an abstain claim), "
          "channel accuracy, interval IoU, direction accuracy, AURC of the agreement-ranked risk-coverage curve, malformed-citation rate. "
          "There are NO cause labels, hence no cause-accuracy metric.", "",
          "## Statistics and pre-registration", "",
          "Paired event bootstrap (per-event seed average, common events, B=2000, numpy default_rng(0), percentile 95% CI); Holm "
          "adjustment of one-sided bootstrap p-values at alpha 0.025 reported as secondary. The test decision rule was REVISED after "
          "seeing dev results (TEST_PREREG.md; PREREG_DEVIATIONS item 17): primary = LB of the claim-precision difference "
          "table_cite+abstain - free_text > 0; unsupported-root-cause reduction scored only where free_text produces > 0 unhedged rc "
          "claims per event per sample, because the original rule failed on a degenerate CI for models that almost never make such "
          "claims. The original rule's verdict is reported alongside. Locked test run once.", ""]
    if judge_dir:
        L += ["## LLM judge", "", "Stratified sample (model x condition x detector) of cited claims, judged by a local model at T=0 with a "
              "fixed rubric (src/judge.py RUBRIC; supported / partially / not_supported / uncitable); compared to the deterministic verifier "
              "(Cohen's kappa, % agreement, bootstrap CIs). Judge model is not one of the generators.", ""]
    (out / "METHODS.md").write_text("\n".join(L) + "\n")


def write_results(out, TV, DV, S, J, test_dir, HH, src, st):
    now = datetime.now(timezone.utc).astimezone(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    L = [f"# RESULTS (generated {now} by src/make_paper_pkg.py from run outputs; sources {json.dumps(src)})", ""]
    for tag, V in (("TEST", TV), ("DEV", DV)):
        L += [f"## {tag}", ""]
        if not V:
            L += [f"{tag} verdict not available.", ""]
            continue
        lv = V["line_verdict"]
        L += [f"- Line-level verdict (revised frozen rule, PRIMARY models): **{lv['primary']['verdict']}** "
              f"(prompted-only: {lv['primary_prompted_only']['verdict']}; secondary models, reported: {lv['secondary_reported']['verdict']})"]
        if lv["primary"].get("missing"):
            L.append(f"- Missing cells: {lv['primary']['missing']}")
        L.append("- Original dev kill-test rule on this split: " + ", ".join(f"{d}: {v['verdict']}" for d, v in V["original_rule"].items()))
        L += ["", "| model | det | prec diff tc+abs - free_text [95% CI] | rule | Holm reject |", "|---|---|---|---|---|"]
        H = V["holm"]["primary_rule_all_cells"]
        for k, c in V["cells"].items():
            if c.get("available"):
                L.append(f"| {c['model']} | {c['det']} | {sci3(c['diff_all'])} | {'PASS' if c['pass'] else 'FAIL'} | {H.get(k, {}).get('reject')} |")
            else:
                L.append(f"| {c['model']} | {c['det']} | missing | - | - |")
        L += ["", "Unsupported root-cause reduction (scored only where free_text > 0):", ""]
        for k, c in V["rc_reduction"].items():
            L.append(f"- {k}: free_text {f3(c.get('free_text_rc_unsup_per_event'))}; diff {sci3(c.get('diff_tcabs_minus_ft'))}; {c['status']}")
        L += ["", "LoRA v2 vs prompted (table_cite+abstain claim precision):", ""]
        for k, c in V["lora_vs_prompted"].items():
            if c.get("available"):
                L.append(f"- {k}: {sci3(c['diff'])} -> {'PASS' if c['pass'] else 'FAIL'}")
        L.append("")
    if S:
        L += ["## DEV detector sensitivity", "", "| model | setting | claim prec | det F1 |", "|---|---|---|---|"]
        L += [f"| {r['model']} | {r['setting']} | {ci3({'mean': r['claim_precision'], 'lo': r['cp_lo'], 'hi': r['cp_hi']})} | {f3(r['det_f1'])} |" for r in S]
        L.append("")
    for tag, j in (J or {}).items():
        if j and (j.get("vs_verifier") or {}).get("n"):
            b = j["vs_verifier"]
            L.append(f"- LLM judge {tag.upper()}: agreement with verifier {b['agreement']:.3f} [{b['agreement_ci'][0]:.3f}, "
                     f"{b['agreement_ci'][1]:.3f}], kappa {b['kappa']:.3f} [{b['kappa_ci'][0]:.3f}, {b['kappa_ci'][1]:.3f}], n={b['n']}; "
                     f"judge 'supported' rate {f3(b['judge_supported_rate_ref_pass'])} (verifier pass) vs "
                     f"{f3(b['judge_supported_rate_ref_fail'])} (verifier fail)")
    L += ["", f"## Compute", "", f"H200 hours for jobs started at/after {HH['since']} UTC: {HH['since_h']:.3f} h ({HH['n_since']} jobs); "
          f"project total {HH['total_h']:.3f} h.", "",
          "## Limitations", "",
          "- No physical cause labels exist: root-cause claims can only be counted as unsupported (unhedged) or hedged; there is no "
          "cause-accuracy metric.",
          "- The independent scorer and the LoRA SFT targets share the notion of a supported claim (item 12 caveat).",
          "- The test decision rule was revised after seeing dev results (disclosed; original-rule verdict reported).",
          "- LLM-judge agreement is a spot check with a single local judge model; the judge's own errors are not adjudicated by humans.",
          "- lstm_telemanom on dev was re-run with the faithful NDT detector; earlier dev lstm numbers (lstm_static) used a static threshold.",
          ""]
    if NOTES:
        L += ["## Package notes (missing inputs / errors)", ""] + [f"- {n}" for n in NOTES]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
