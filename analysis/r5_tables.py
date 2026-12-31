"""Round 5: tables (.tex + markdown fragment) from r5_control.json and the ranker dev reports."""
import json, sys
B = sys.argv[1]; SUB = sys.argv[2] if len(sys.argv) > 2 else "r5"; PFX = sys.argv[3] if len(sys.argv) > 3 else "r5"
J = json.load(open(f"{B}/{SUB}/out/r5_control.json"))
DETS = [("oracle", "Oracle"), ("robust_z", "Robust z"), ("lstm_telemanom", "Telemanom")]
BASES = [("plain", "plain"), ("filt_k4", "K=4"), ("filt_sign", "sign-rule")]
LR_ = [("agreement", "agreement"), ("lr", "LR"), ("gbm", "GBM")]; SR = [("lr", "LR"), ("gbm", "GBM"), ("heur", "heuristic")]
def d(c, tex=False):
    s = f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
    return s.replace("-", "$-$") if tex else s.replace("-", "−")
def cls(c): return "L" if c["lo"] > 0 else ("S" if c["hi"] < 0 else "=")
md = []
# full pairing table (markdown)
md.append("### Table R5-1. All pairings: Δ = 7B LoRA − script (micro; 95% CI). PE = per-event matching to the LoRA's per-event kept count; GL = global thinning of both sides to K=4's full yield. Negative = script ahead.\n")
md.append("| Detector | Script | LoRA ranker | Script ranker | PE Δ strict | PE Δ fixed | GL Δ strict | GL Δ fixed | coverage LoRA / script (PE) |\n|---|---|---|---|---|---|---|---|---|")
for det, dn in DETS:
    for b, bn in BASES:
        for l, ln in LR_:
            for s, sn in SR:
                P = J[det]["pairs"][f"{l}|{s}_{b}"]; pe = P["per_event"]; g = P["global"]
                gs = (d(g["delta"]["micro_strict"]), d(g["delta"]["micro_frozen"])) if isinstance(g, dict) else ("not reachable", "")
                md.append(f"| {dn} | {bn} | {ln} | {sn} | {d(pe['delta']['micro_strict'])} | {d(pe['delta']['micro_frozen'])} | {gs[0]} | {gs[1]} | {pe['lora_coverage']:.3f} / {pe['script_coverage']:.3f} |")
# headline tex
t = [r"\begin{tabular}{lllllll}", r"\toprule", r"Detector & Script & Pairing (LoRA vs script) & PE $\Delta$ strict & PE $\Delta$ fixed & GL $\Delta$ strict & GL $\Delta$ fixed \\", r"\midrule"]
HEAD = [("agreement", "gbm", "agreement vs GBM"), ("lr", "lr", "LR vs LR"), ("gbm", "gbm", "GBM vs GBM (best vs best)")]
md.append("\n### Table R5-2. Headline pairings (like-for-like and best-vs-best; both sides' best ranker by out-of-fold dev score is GBM). Δ strict / fixed, micro.\n")
md.append("| Detector | Script | Pairing | PE Δ strict | PE Δ fixed | GL Δ strict | GL Δ fixed |\n|---|---|---|---|---|---|---|")
for det, dn in DETS:
    for b, bn in BASES:
        for l, s, nm in HEAD:
            P = J[det]["pairs"][f"{l}|{s}_{b}"]; pe = P["per_event"]["delta"]; g = P["global"]
            gl = (d(g["delta"]["micro_strict"]), d(g["delta"]["micro_frozen"])) if isinstance(g, dict) else ("n/r", "n/r")
            glt = (d(g["delta"]["micro_strict"], True), d(g["delta"]["micro_frozen"], True)) if isinstance(g, dict) else ("n/r", "n/r")
            md.append(f"| {dn} | {bn} | {nm} | {d(pe['micro_strict'])} | {d(pe['micro_frozen'])} | {gl[0]} | {gl[1]} |")
            t.append(f"{dn} & {bn} & {nm} & {d(pe['micro_strict'], True)} & {d(pe['micro_frozen'], True)} & {glt[0]} & {glt[1]} \\\\".replace("Robust z", r"Robust $z$"))
    t.append(r"\midrule")
t[-1] = r"\bottomrule"; t.append(r"\end{tabular}")
open(f"{B}/{PFX}_table_headline_pairings.tex", "w").write("% Round 5: 7B LoRA - script at matched yield, symmetric rankers. PE: per-event matching; GL: global thinning to K=4's full yield; n/r: script cannot reach it. Paired event bootstrap B=2000, rng 0.\n" + "\n".join(t) + "\n")
# ranker dependence
md.append("\n### Table R5-3. Ranker dependence (strict, micro). L = significant LoRA lead, = = no detectable difference, S = significant script lead. Cells: per-event / global for the 9 pairings (LoRA agreement, LR, GBM × script LR, GBM, heuristic).\n")
md.append("| Detector | Script | agr–LR | agr–GBM | agr–heur | LR–LR | LR–GBM | LR–heur | GBM–LR | GBM–GBM | GBM–heur | Depends on ranker? |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
t3 = [r"\begin{tabular}{ll" + "c" * 9 + "l}", r"\toprule", r"Detector & Script & \multicolumn{3}{c}{LoRA: agreement} & \multicolumn{3}{c}{LoRA: LR} & \multicolumn{3}{c}{LoRA: GBM} & Depends? \\",
      r" & & LR & GBM & heur. & LR & GBM & heur. & LR & GBM & heur. & \\", r"\midrule"]
dep = {}
for det, dn in DETS:
    for b, bn in BASES:
        cells, allc = [], set()
        for l, _ in LR_:
            for s, _ in SR:
                P = J[det]["pairs"][f"{l}|{s}_{b}"]; a = cls(P["per_event"]["delta"]["micro_strict"])
                g = cls(P["global"]["delta"]["micro_strict"]) if isinstance(P["global"], dict) else "–"
                cells.append(f"{a}/{g}"); allc |= {a} | ({g} if g != "–" else set())
        verdict = ("no: " + {"L": "LoRA lead", "=": "tie", "S": "script lead"}[allc.pop()]) if len(allc) == 1 else "yes (" + ", ".join(sorted({"L": "lead", "=": "tie", "S": "script lead"}[x] for x in allc)) + ")"
        dep[(det, b)] = verdict
        md.append(f"| {dn} | {bn} | " + " | ".join(cells) + f" | {verdict} |")
        t3.append(f"{dn if b == 'plain' else ''} & {bn} & " + " & ".join(cells) + f" & {verdict} \\\\".replace("Robust z", r"Robust $z$"))
    t3.append(r"\midrule")
t3[-1] = r"\bottomrule"; t3.append(r"\end{tabular}")
open(f"{B}/{PFX}_table_ranker_dependence.tex", "w").write("% Round 5: ranker dependence of 7B LoRA - script (strict micro). L: CI > 0; =: CI covers 0; S: CI < 0. per-event / global (--: script cannot reach K=4's yield).\n" + "\n".join(t3) + "\n")
# coverage table
md.append("\n### Table R5-4. Coverage (paper definition) at 1.0 and 2.0 claims per event and at the matched yield (K=4's full yield; global thinning). Gap = LoRA − script, 95% CI.\n")
md.append("| Detector | Yield | LoRA agreement | LoRA GBM | plain GBM | plain LR | K=4 GBM | sign-rule GBM | gap LoRA agr − plain GBM | gap LoRA GBM − plain GBM (best vs best) | max |gap| over pairings |\n|---|---|---|---|---|---|---|---|---|---|---|")
t4 = [r"\begin{tabular}{llcccccc}", r"\toprule", r"Detector & Yield & LoRA agr. & LoRA GBM & plain GBM & plain LR & sign GBM & gap (best vs best) \\", r"\midrule"]
for det, dn in DETS:
    D = J[det]
    for Y in ("1.0", "2.0", "matched"):
        if Y == "matched":
            ty = D["target_yield"]; cov = {"lora7": D["lora"]["agreement"]["global"]["coverage"], "lora_gbm": D["lora"]["gbm"]["global"]["coverage"]}
            for a in ("gbm_plain", "lr_plain", "gbm_filt_k4", "gbm_filt_sign"):
                cov[a] = D["scripts"][a].get("global", {}).get("coverage")
            g1 = D["pairs"]["agreement|gbm_plain_plain"] if False else D["pairs"]["agreement|gbm_plain"]["global"]["delta"]["coverage"]
            g2 = D["pairs"]["gbm|gbm_plain"]["global"]["delta"]["coverage"]
            gaps = [abs(D["pairs"][f"{l}|{a}"]["global"]["delta"]["coverage"]["mean"]) for l, _ in LR_ for a in ("lr_plain", "gbm_plain", "heur_plain", "lr_filt_k4", "gbm_filt_sign", "lr_filt_sign") if isinstance(D["pairs"][f"{l}|{a}"]["global"], dict)]
            yl = f"{ty:.2f} (matched)"
        else:
            G = D["coverage_gaps"][Y]
            cov = {"lora7": G["lora7|gbm_plain"]["lora_cov"], "lora_gbm": G["lora_gbm|gbm_plain"]["lora_cov"]}
            for a in ("gbm_plain", "lr_plain", "gbm_filt_k4", "gbm_filt_sign"):
                k = f"lora7|{a}"; cov[a] = G[k]["script_cov"] if k in G else None
            g1, g2 = G["lora7|gbm_plain"]["gap"], G["lora_gbm|gbm_plain"]["gap"]; gaps = [abs(v["gap"]["mean"]) for v in G.values()]; yl = Y
        f = lambda x: "n/r" if x is None else f"{x:.3f}"
        md.append(f"| {dn} | {yl} | {f(cov['lora7'])} | {f(cov['lora_gbm'])} | {f(cov['gbm_plain'])} | {f(cov['lr_plain'])} | {f(cov['gbm_filt_k4'])} | {f(cov['gbm_filt_sign'])} | {d(g1)} | {d(g2)} | {max(gaps):.3f} |")
        t4.append(f"{dn if Y == '1.0' else ''} & {yl} & {f(cov['lora7'])} & {f(cov['lora_gbm'])} & {f(cov['gbm_plain'])} & {f(cov['lr_plain'])} & {f(cov['gbm_filt_sign'])} & {d(g2, True)} \\\\".replace("Robust z", r"Robust $z$"))
    t4.append(r"\midrule")
t4[-1] = r"\bottomrule"; t4.append(r"\end{tabular}")
open(f"{B}/{PFX}_table_coverage.tex", "w").write("% Round 5: coverage at fixed and matched yields (global thinning), LoRA by agreement / by GBM vs scripts by GBM / LR; gap = LoRA GBM - plain GBM with 95% CI. n/r: not reachable.\n" + "\n".join(t4) + "\n")
open(f"{B}/{PFX}_tables_fragment.md", "w").write("\n".join(md) + "\n")
json.dump({f"{k[0]}|{k[1]}": v for k, v in dep.items()}, open(f"{B}/{SUB}/out/ranker_dependence.json", "w"), indent=1)
print("\n".join(md[md.index(next(x for x in md if "Table R5-2" in x)):]))
