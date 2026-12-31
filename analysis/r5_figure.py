"""Round 5, Section 5.3 figure: strict micro precision (top) and coverage (bottom) vs claims per event, one column per detector.
Curves: 7B LoRA ranked by agreement (only from its lowest attainable yield), 7B LoRA ranked by its best dev-fitted ranker (GBM),
plain script ranked by GBM and by LR, K=4 script ranked by GBM, sign-rule script ranked by GBM. Dotted vertical line: K=4's full yield (the matched yield).
Okabe-Ito colour-blind-safe palette plus distinct line styles and markers. Input: r5_precision_vs_yield.csv, r5_control.json.
usage: python r5_figure.py R5_OUT_DIR FIG_BASENAME"""
import csv, json, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D, OUT = sys.argv[1:3]
J = json.load(open(f"{D}/r5_control.json"))
pts = defaultdict(list)
for r in csv.DictReader(open(f"{D}/r5_precision_vs_yield.csv")):
    pts[(r["detector"], r["arm"])].append((float(r["yield"]), float(r["micro_strict"]), float(r["coverage"])))
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
ARMS = [("lora7", "7B LoRA, agreement", "#000000", "-", "o"),
        ("lora_gbm", "7B LoRA, learned (GBM)", "#0072B2", "-", "s"),
        ("gbm_plain", "plain script, GBM", "#E69F00", "--", "^"),
        ("lr_plain", "plain script, LR", "#D55E00", ":", "v"),
        ("gbm_filt_k4", "$K{=}4$ script, GBM", "#CC79A7", (0, (5, 1, 1, 1)), "P"),
        ("gbm_filt_sign", "sign-rule script, GBM", "#009E73", "-.", "D")]
DET = [("oracle", "Oracle"), ("robust_z", "Robust $z$"), ("lstm_telemanom", "Telemanom")]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
for j, (det, title) in enumerate(DET):
    lo = J[det]["lowest_yield"]["lora7"]; ty = J[det]["target_yield"]
    for arm, lab, col, ls, mk in ARMS:
        p = sorted(pts[(det, arm)])
        if arm == "lora7": p = [t for t in p if t[0] >= lo - 1e-9]
        if not p: continue
        xs, ps, cs = zip(*p)
        ax[0, j].plot(xs, ps, color=col, ls=ls, marker=mk, ms=2.6, lw=1.2, label=lab)
        ax[1, j].plot(xs, cs, color=col, ls=ls, marker=mk, ms=2.0, lw=1.0)
    for i in (0, 1): ax[i, j].axvline(ty, color="0.6", lw=0.7, ls=(0, (1, 2)))
    ax[0, j].set_title(title); ax[1, j].set_xlabel("claims per event")
    ax[1, j].set_ylim(0, 1.02); ax[1, j].set_xlim(0, 4.1)
    ax[0, j].grid(alpha=0.25, lw=0.5); ax[1, j].grid(alpha=0.25, lw=0.5)
ax[0, 0].set_ylabel("strict precision (micro)"); ax[1, 0].set_ylabel("coverage")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)
print("saved", OUT)
