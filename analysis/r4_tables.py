#!/usr/bin/env python3
"""the authors 2026-12-30: build ROUND4 tables (.tex + markdown fragments) from r4/out/r4_control.json."""
import json, sys, os
B = sys.argv[1]; J = json.load(open(f"{B}/r4/out/r4_control.json")); OUT = sys.argv[2]
DETS = [("oracle", "Oracle"), ("robust_z", "Robust z"), ("lstm_telemanom", "Telemanom")]
BASES = [("plain", "plain"), ("filt_k4", "K=4"), ("filt_sign", "sign-rule")]
RKS = [("gbm", "GBM"), ("lr", "LR"), ("heur", "best heuristic"), ("sign", "sign score"), ("absz", "|peak z|")]
def f(x): return "--" if x is None else f"{x:.3f}"
def d(c, tex=False):
    if not c: return "--"
    s = f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
    return s.replace("-", "$-$") if tex else s.replace("-", "−")
md = []; 
# Table 1: per-event matched
t1 = [r"\begin{tabular}{llrrrl}", r"\toprule", r"Detector & Script (ranker) & claims/ev & cov. & strict P & $\Delta$ strict (LoRA$-$script) [95\% CI] \\", r"\midrule"]
md.append("### Table R4-1. Per-event matched yield (script thinned to the LoRA's per-event kept count; strict micro)\n")
md.append("| Detector | Script | Ranker | claims/event | coverage | strict P | Δ strict [95% CI] | Δ strict, stratified CI | Δ fixed [95% CI] |\n|---|---|---|---|---|---|---|---|---|")
for det, dn in DETS:
    D = J[det]; L = D["lora7_per_event_counts"]
    md.append(f"| {dn} | **7B LoRA (agreement)** | | {L['claims_per_event']:.2f} | {L['coverage_min1']:.3f} | | | | |")
    t1.append(f"{dn} & 7B LoRA (agreement) & {L['claims_per_event']:.2f} & {L['coverage_min1']:.3f} & & \\\\")
    for b, bn in BASES:
        for rk, rn in RKS:
            a = D["arms"].get(f"{rk}_{b}")
            if not a: continue
            pe = a["per_event"]; dl = pe["lora7_minus_arm"]
            md.append(f"| {dn} | {bn} | {rn} | {pe['claims_per_event']:.2f} | {pe['coverage']:.3f} | {f(pe['precision']['micro_strict'])} | {d(dl['micro_strict'])} | {d(pe.get('lora7_minus_arm_stratified',{}).get('micro_strict'))} | {d(dl['micro_frozen'])} |")
            if rk == "gbm":
                t1.append(f" & {bn} (GBM) & {pe['claims_per_event']:.2f} & {pe['coverage']:.3f} & {f(pe['precision']['micro_strict'])} & {d(dl['micro_strict'], True)} \\\\")
    t1.append(r"\midrule")
t1[-1] = r"\bottomrule"; t1.append(r"\end{tabular}")
open(f"{OUT}/r4_table_ranker_matched.tex", "w").write("% Round 4: GBM-ranked scripts thinned per event to the 7B LoRA's per-event kept count (test, strict micro)\n" + "\n".join(t1) + "\n")
# Table 2: global thinning to K4 yield
md.append("\n### Table R4-2. Global thinning to the K=4 full yield (script threshold on dev-CDF score; LoRA by agreement)\n")
md.append("| Detector | Target yield | Arm | strict P | coverage | Δ strict [95% CI] | Δ fixed [95% CI] |\n|---|---|---|---|---|---|---|")
t2 = [r"\begin{tabular}{llrrl}", r"\toprule", r"Detector & Arm & strict P & cov. & $\Delta$ strict [95\% CI] \\", r"\midrule"]
for det, dn in DETS:
    D = J[det]; L = D["lora7_thinned"]; ty = D["target_yield"]
    md.append(f"| {dn} | {ty:.2f} | **7B LoRA thinned** | {f(L['micro_strict'])} | {L['coverage']:.3f} | | |")
    md.append(f"| {dn} | {ty:.2f} | K=4 full output (headline) | {f(D['k4_full']['micro_strict'])} | {D['k4_full']['coverage']:.3f} | {d(D['headline_lora7_minus_k4_full']['micro_strict'])} | {d(D['headline_lora7_minus_k4_full']['micro_frozen'])} |")
    t2.append(f"{dn} & 7B LoRA thinned ({ty:.2f}/ev) & {f(L['micro_strict'])} & {L['coverage']:.3f} & \\\\")
    t2.append(f" & K=4 full & {f(D['k4_full']['micro_strict'])} & {D['k4_full']['coverage']:.3f} & {d(D['headline_lora7_minus_k4_full']['micro_strict'], True)} \\\\")
    for b, bn in BASES:
        for rk, rn in RKS:
            a = D["arms"].get(f"{rk}_{b}")
            if not a: continue
            g = a.get("global")
            if not g or isinstance(g, str) or "precision" not in g:
                md.append(f"| {dn} | {ty:.2f} | {bn}, {rn} | not reachable (full yield {a.get('full_yield', 0):.2f}) | | | |"); continue
            md.append(f"| {dn} | {ty:.2f} | {bn}, {rn} | {f(g['precision']['micro_strict'])} | {g['coverage']:.3f} | {d(g['lora7_minus_arm']['micro_strict'])} | {d(g['lora7_minus_arm']['micro_frozen'])} |")
            if rk == "gbm" and b != "filt_k4":
                t2.append(f" & {bn} (GBM) & {f(g['precision']['micro_strict'])} & {g['coverage']:.3f} & {d(g['lora7_minus_arm']['micro_strict'], True)} \\\\")
    t2.append(r"\midrule")
t2[-1] = r"\bottomrule"; t2.append(r"\end{tabular}")
open(f"{OUT}/r4_table_global_thinning.tex", "w").write("% Round 4: global thinning to the K=4 full yield (test, strict micro). K=4 GBM thinned to its own full yield = K=4 full.\n" + "\n".join(t2) + "\n")
# Table 3: curves
md.append("\n### Table R4-3. Strict precision / coverage vs yield (claims per event); LoRA by agreement, scripts by dev-trained GBM\n")
md.append("† = below the LoRA's lowest attainable yield (value held at its top agreement level, not a real operating point). Δ = LoRA − GBM arm, strict, 95% CI (paired event bootstrap; grid rows hold the yield fixed in every replicate). ‡ = the K=4 target-yield row: its Δ vs GBM plain is the canonical global-thinning CI of Table R4-2 (target re-estimated per replicate, as in the headline), not the fixed-yield grid CI.\n")
md.append("| Detector | Yield | 7B LoRA | GBM plain | GBM K=4 | GBM sign-rule | Δ vs GBM plain | Δ vs GBM K=4 |\n|---|---|---|---|---|---|---|---|")
t3 = [r"\begin{tabular}{lrllll}", r"\toprule", r"Detector & Yield & 7B LoRA P/cov & GBM plain P/cov & GBM K=4 P/cov & GBM sign P/cov \\", r"\midrule"]
for det, dn in DETS:
    C = J[det]["curves"]; ks = sorted(C, key=lambda k: C[k]["yield"])
    lv = [(round(C[k]["lora7"]["micro_strict"], 4), round(C[k]["lora7"]["coverage"], 3)) for k in ks]
    for i, k in enumerate(ks):
        P = C[k]; held = (i + 1 < len(ks) and lv[i] == lv[i + 1]) or (i > 0 and lv[i] == lv[i - 1])
        def pc(a):
            v = P.get(a); return "--" if not v else f"{v['micro_strict']:.3f} / {v['coverage']:.2f}"
        lo = pc("lora7") + (" †" if held else "")
        dl = (P.get("gbm_plain") or {}).get("lora7_minus", {}).get("micro_strict"); dk = (P.get("gbm_filt_k4") or {}).get("lora7_minus", {}).get("micro_strict")
        tgt_row = abs(P["yield"] - J[det]["target_yield"]) < 1e-3
        if tgt_row:  # canonical: the global-thinning arm (target = K=4 full yield re-estimated in every replicate, as in the headline)
            gg = J[det]["arms"]["gbm_plain"].get("global")
            if isinstance(gg, dict): dl = gg["lora7_minus_arm"]["micro_strict"]
        md.append(f"| {dn} | {P['yield']:.2f}{' ‡' if tgt_row else ''} | {lo} | {pc('gbm_plain')} | {pc('gbm_filt_k4')} | {pc('gbm_filt_sign')} | {d(dl)} | {d(dk)} |")
        t3.append(f"{dn if i == 0 else ''} & {P['yield']:.2f} & {lo.replace('†', '$^\\dagger$')} & {pc('gbm_plain')} & {pc('gbm_filt_k4')} & {pc('gbm_filt_sign')} \\\\")
    t3.append(r"\midrule")
t3[-1] = r"\bottomrule"; t3.append(r"\end{tabular}")
open(f"{OUT}/r4_table_precision_coverage_vs_yield.tex", "w").write("% Round 4: strict micro precision / coverage vs yield. dagger: below the LoRA's lowest attainable yield (held).\n" + "\n".join(t3) + "\n")
# Table 4: coverage at round-3 targets
md.append("\n### Table R4-4. Coverage at the round-3 matched yields (paper definition; round-3 |peak z| rank thinning)\n")
md.append("| Detector | Target | Yield | 7B LoRA thinned | script full | plain thinned | K=4 thinned |\n|---|---|---|---|---|---|---|")
for det, dn in DETS:
    for tk, T in J[det]["coverage_round3_targets"].items():
        base = tk.split("=")[1]
        md.append(f"| {dn} | {base} full | {T['target_yield']:.2f} | {f(T.get('lora7_thinned'))} | {f(T.get(base + '_full'))} | {f(T.get('rk_plain_thinned'))} | {f(T.get('rk_filt_k4_thinned'))} |")
# Table 5: stratified
md.append("\n### Table R4-5. Stratified bootstrap (events resampled within mission1 / mission2 / synthetic), headline LoRA thinned − K=4 full\n")
md.append("| Detector | strata (n events) | Δ strict, plain bootstrap | Δ strict, stratified | Δ fixed, stratified | per-stratum strict points |\n|---|---|---|---|---|---|")
t5 = [r"\begin{tabular}{llll}", r"\toprule", r"Detector & $\Delta$ strict (event bootstrap) & $\Delta$ strict (stratified) & $\Delta$ fixed (stratified) \\", r"\midrule"]
for det, dn in DETS:
    D = J[det]; hs = D["headline_stratified"]; h = D["headline_lora7_minus_k4_full"]
    ps = D.get("headline_per_stratum_point", {})
    pss = "; ".join(f"{k} {v['micro_strict']:+.3f} (n={v.get('n', '?')})" if isinstance(v, dict) and "micro_strict" in v else f"{k} {v}" for k, v in ps.items())
    md.append(f"| {dn} | {', '.join(f'{k} {v}' for k, v in D['strata'].items())} | {d(h['micro_strict'])} | {d(hs['micro_strict'])} | {d(hs['micro_frozen'])} | {pss} |")
    t5.append(f"{dn} & {d(h['micro_strict'], True)} & {d(hs['micro_strict'], True)} & {d(hs['micro_frozen'], True)} \\\\")
t5 += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/r4_table_stratified.tex", "w").write("% Round 4: stratified (mission1/mission2/synthetic) paired event bootstrap, B=2000, rng 0; LoRA thinned - K=4 full, micro\n" + "\n".join(t5) + "\n")
open(f"{OUT}/r4_tables_fragment.md", "w").write("\n".join(md) + "\n")
print("ok", len(md))
