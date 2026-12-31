"""Round 5b: (i) full 9-pairing table (.tex) for plain / K=4 / sign-rule x 3 detectors, strict, per-event and global;
(ii) symmetric results below the matched yield (1, 2, 3 claims per event; global thinning; paired event bootstrap) for
GBM vs GBM (best vs best) and LR vs LR. usage: python r5b_tables.py BASE SUBDIR PREFIX"""
import json, sys
B, SUB, PFX = sys.argv[1:4]; J = json.load(open(f"{B}/{SUB}/out/r5_control.json"))
DETS = [("oracle", "Oracle", r"Oracle"), ("robust_z", "Robust z", r"Robust $z$"), ("lstm_telemanom", "Telemanom", "Telemanom")]
BASES = [("plain", "plain"), ("filt_k4", "$K{=}4$"), ("filt_sign", "sign-rule")]
LR_ = [("agreement", "agreement"), ("lr", "LR"), ("gbm", "GBM")]; SR = [("lr", "LR"), ("gbm", "GBM"), ("heur", "heuristic")]
def d(c, tex=True):
    s = f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
    return s.replace("-", "$-$") if tex else s.replace("-", "−")
def mark(c): return r"$^{\uparrow}$" if c["lo"] > 0 else (r"$^{\downarrow}$" if c["hi"] < 0 else "")
t = ["% Round 5b: all 9 ranker pairings, 7B LoRA - script, strict micro precision at the matched yield (K=4's full yield).",
     "% PE: per-event matching to the LoRA's per-event kept count; GL: global thinning of both sides (n/r: the script cannot reach the yield).",
     "% up arrow: CI > 0 (model ahead); down arrow: CI < 0 (script ahead). Paired event bootstrap, B = 2000, rng 0.",
     r"\begin{tabular}{llllll}", r"\toprule", r"Detector & Script & LoRA ranker & Script ranker & PE $\Delta$ strict & GL $\Delta$ strict \\", r"\midrule"]
for det, _, dt in DETS:
    for bi, (b, bn) in enumerate(BASES):
        for li, (l, ln) in enumerate(LR_):
            for si, (sr, sn) in enumerate(SR):
                P = J[det]["pairs"][f"{l}|{sr}_{b}"]; pe = P["per_event"]["delta"]["micro_strict"]; g = P["global"]
                gl = (d(g["delta"]["micro_strict"]) + mark(g["delta"]["micro_strict"])) if isinstance(g, dict) else "n/r"
                t.append(f"{dt if (bi == 0 and li == 0 and si == 0) else ''} & {bn if (li == 0 and si == 0) else ''} & {ln if si == 0 else ''} & {sn} & {d(pe)}{mark(pe)} & {gl} \\\\")
        if bi < 2: t.append(r"\cmidrule(l){2-6}")
    t.append(r"\midrule")
t[-1] = r"\bottomrule"; t.append(r"\end{tabular}")
open(f"{B}/{PFX}_table_all_pairings.tex", "w").write("\n".join(t) + "\n")
# below matched yield
md = ["| Detector | Yield | Script | Pairing | LoRA strict | script strict | Δ strict [95% CI] | Δ fixed [95% CI] | coverage gap (LoRA − script) |", "|---|---|---|---|---|---|---|---|---|"]
t2 = ["% Round 5b: symmetric pairings below the matched yield (global thinning of both sides to a fixed yield). Delta = 7B LoRA - script, micro; coverage gap = LoRA - script.",
      r"\begin{tabular}{lllllll}", r"\toprule", r"Detector & Yield & Script & Pairing & $\Delta$ strict & $\Delta$ fixed & coverage gap \\", r"\midrule"]
PAIRS = [("gbm", "gbm", "GBM vs GBM"), ("lr", "lr", "LR vs LR")]
for det, dn, dt in DETS:
    for yi, Y in enumerate(("1.0", "2.0", "3.0")):
        G = J[det]["coverage_gaps"][Y]
        for b, bn in BASES:
            for l, sr, nm in PAIRS:
                k = f"lora_{l}|{sr}_{b}"
                if k not in G:
                    md.append(f"| {dn} | {Y} | {bn.replace('$K{=}4$', 'K=4')} | {nm} | | | not reachable | | |")
                    t2.append(f"{dt if yi == 0 and b == 'plain' and l == 'gbm' else ''} & {Y if b == 'plain' and l == 'gbm' else ''} & {bn} & {nm} & n/r & & \\\\"); continue
                v = G[k]
                md.append(f"| {dn} | {Y} | {bn.replace('$K{=}4$', 'K=4')} | {nm} | {v['lora_strict']:.3f} | {v['script_strict']:.3f} | {d(v['delta_strict'], False)} | {d(v['delta_fixed'], False)} | {d(v['gap'], False)} |")
                t2.append(f"{dt if yi == 0 and b == 'plain' and l == 'gbm' else ''} & {Y if b == 'plain' and l == 'gbm' else ''} & {bn} & {nm} & {d(v['delta_strict'])}{mark(v['delta_strict'])} & {d(v['delta_fixed'])}{mark(v['delta_fixed'])} & {d(v['gap'])} \\\\")
        t2.append(r"\cmidrule(l){2-7}" if yi < 2 else r"\midrule")
t2[-1] = r"\bottomrule"; t2.append(r"\end{tabular}")
open(f"{B}/{PFX}_table_below_matched.tex", "w").write("\n".join(t2) + "\n")
open(f"{B}/{PFX}_below_matched_fragment.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
