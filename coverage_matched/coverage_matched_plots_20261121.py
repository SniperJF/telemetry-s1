#!/usr/bin/env python3
"""Plots for the POST-HOC coverage-matched analysis (PREREG_DEVIATIONS item 18). Reads only the CSVs written by
src_extra/coverage_matched_20261121.py; writes PNGs into the same supplement folder."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(os.environ.get("TS1_COV_OUT", "coverage_matched_out"))
cur = pd.read_csv(OUT / "curves.csv")
ac = pd.read_csv(OUT / "aurc_common_range.csv")
LORA = {"Qwen2.5-3B-Instruct": "Qwen2.5-3B-Instruct-lora-sft-v2", "Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct-lora-sft-v2"}
DETS = ["oracle", "robust_z", "lstm_telemanom"]
STY = [("free_text", "base", "free_text", "oracle", "tab:gray", "--"),
       ("free_text+abstain", "base", "free_text+abstain", "oracle", "tab:gray", ":"),
       ("prompted table_cite", "base", "table_cite", None, "tab:blue", ":"),
       ("prompted table_cite+abstain", "base", "table_cite+abstain", None, "tab:blue", "-"),
       ("LoRA v2 table_cite", "lora", "table_cite", None, "tab:red", ":"),
       ("LoRA v2 table_cite+abstain", "lora", "table_cite+abstain", None, "tab:red", "-")]


def curve(model, cond, det, score):
    d = cur[(cur.model == model) & (cur.cond == cond) & (cur.det == det) & (cur.score == score)].sort_values("coverage")
    return d


for score in ("agreement", "self_conf"):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
    for r, base in enumerate(LORA):
        for c, det in enumerate(DETS):
            ax = axes[r, c]
            for lab, who, cond, fdet, col, ls in STY:
                m = base if who == "base" else LORA[base]
                d = curve(m, cond, fdet or det, score)
                if d.empty:
                    continue
                # mixed-selector curve: precision is flat from 0 to the first operating point, then between points
                x = np.concatenate([[0.0], d.coverage.to_numpy()])
                y = np.concatenate([[d.precision_event_macro.iloc[0]], d.precision_event_macro.to_numpy()])
                ax.plot(x, y, ls=ls, color=col, lw=2 if ls == "-" else 1.3, label=lab, marker="o" if ls == "-" else None, ms=3)
                if ls == "-" or lab == "free_text":
                    ax.fill_between(d.coverage, d.precision_lo, d.precision_hi, color=col, alpha=0.12, lw=0)
            dl = curve(LORA[base], "table_cite+abstain", det, score)
            if not dl.empty:
                ax.axvline(dl.coverage.max(), color="tab:red", lw=0.8, alpha=0.5)
            ax.set_title(f"{base.replace('-Instruct', '')} | detector={det}", fontsize=10)
            ax.set_xlim(0, 1.02); ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            if r == 1:
                ax.set_xlabel("coverage = share of event-seeds with >=1 substantive claim kept")
            if c == 0:
                ax.set_ylabel("claim precision (event-macro)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    sc = "self-consistency agreement (k/8)" if score == "agreement" else "self-reported confidence"
    fig.suptitle(f"POST-HOC precision vs coverage, TEST split, ranked by {sc}. Bands: 95% event-bootstrap CI (B=2000). "
                 "Red line: LoRA tc+abs coverage.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / f"precision_coverage_{score}.png", dpi=150)
    plt.close(fig)

# claim-yield axis (agreement): micro precision vs retained substantive claims per event-seed
fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
for r, base in enumerate(LORA):
    for c, det in enumerate(DETS):
        ax = axes[r, c]
        for lab, who, cond, fdet, col, ls in STY:
            m = base if who == "base" else LORA[base]
            d = cur[(cur.model == m) & (cur.cond == cond) & (cur.det == (fdet or det)) & (cur.score == "agreement")].sort_values("claims_per_event_seed")
            if d.empty:
                continue
            x = np.concatenate([[0.0], d.claims_per_event_seed.to_numpy()])
            y = np.concatenate([[d.precision_micro.iloc[0]], d.precision_micro.to_numpy()])
            ax.plot(x, y, ls=ls, color=col, lw=2 if ls == "-" else 1.3, label=lab, marker="o" if ls == "-" else None, ms=3)
        ax.set_title(f"{base.replace('-Instruct', '')} | detector={det}", fontsize=10)
        ax.set_xlim(0, 12); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        if r == 1:
            ax.set_xlabel("retained substantive claims per event-seed (claim yield)")
        if c == 0:
            ax.set_ylabel("claim precision (micro, retained claims)")
axes[0, 0].legend(fontsize=7, loc="lower left")
fig.suptitle("POST-HOC precision vs claim yield, TEST split, threshold on self-consistency agreement k/8 "
             "(free_text reaches ~20 claims/event-seed; x-axis cut at 12)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / "precision_yield_agreement.png", dpi=150)
plt.close(fig)

# AURC common-range bar chart (agreement)
d = ac[(ac.score == "agreement") & (ac.arm.isin(["free_text", "prompted_tc+abs", "lora_tc+abs"]))]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, base in zip(axes, LORA):
    x = np.arange(len(DETS))
    for i, (arm, col) in enumerate((("free_text", "tab:gray"), ("prompted_tc+abs", "tab:blue"), ("lora_tc+abs", "tab:red"))):
        v = d[(d.base == base) & (d.arm == arm)].set_index("det").reindex(DETS)
        ax.bar(x + (i - 1) * 0.27, v.aurc_common, 0.27, color=col, label=arm,
               yerr=[v.aurc_common - v.lo, v.hi - v.aurc_common], capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(DETS)
    ax.set_title(base.replace("-Instruct", "") + " (AURC on common coverage range, lower = better)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("AURC (mean risk = 1 - precision)")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "aurc_common_agreement.png", dpi=150)
print("plots written")
