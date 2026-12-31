"""Round 4 step 2: append lag-sensitivity and stratified full-output sections to ROUND4_ANALYSES.md; write r4_table_fullout_stratified.tex."""
import json, sys
B = sys.argv[1]
F = json.load(open(f"{B}/r4/out/r4_fullout_stratified.json")); LF = json.load(open(f"{B}/r4lag/lag_flips.json"))
LC = json.load(open(f"{B}/r4lag/lag_comparison.json"))
DN = {"oracle": "Oracle", "robust_z": "Robust z", "lstm_telemanom": "Telemanom"}
AN = {"plain": "plain", "filt_k4": "K=4", "filt_sign": "sign-rule", "filt_primary": "free variant (filt_primary)"}
def d(c, tex=False):
    s = f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
    return s.replace("-", "$-$") if tex else s.replace("-", "−")
t = LF["total"]
md = ["", "---", "", "## Appendix (step 2, appended after commit d325662)", "",
"### 4a (completed). Strict onset-lag tolerance sensitivity",
"Full rescoring with `kill_test/strict_scorer_lagcheck.py` (stated lag must be within max(60 s, 25% of the onset gap)) of every test",
"output: the regenerated LLM runs (base and LoRA, both conditions, 3 detectors, all seeds), the base runs and the filtered scripts",
"(primary, K=4, sign-rule), plus the per-claim files used by the matched-yield analyses (`r4_lagcheck.sh` on the GPU server;",
"comparison scripts `r4_lagflips.py`, `r4_lagcmp.py`; outputs `results/round4/lag/`).", "",
f"- Claims scored: {t['n']:,} ({t['n_tr']:,} temporal relations). Temporal relations failing the new lag test (check a): {t['tr_a_fail']:,}; "
f"most already failed strict for other reasons. **Claims that flip strict pass → fail: {t['fail_new']}** (all temporal relations); none flip fail → pass.",
"- **All 345 flips are in the untuned base Qwen2.5-3B/7B-Instruct outputs.** The 7B and 3B LoRA outputs, the base_test runs and every",
"  script arm (plain, primary, K=4, sign-rule) have zero flips; the per-claim file behind the matched-yield analyses (27,025 claims) is unchanged.", "",
"| Condition | Detector | Base model | claims | temporal rel. | flips → fail | strict micro before → after |", "|---|---|---|---|---|---|---|"]
for r in LF["by_run_group"]:
    if r["fail_new"]:
        md.append(f"| {r['cond']} | {DN.get(r['det'], r['det'])} | {r['model']} | {r['n']:,} | {r['n_tr']:,} | {r['fail_new']} | {r['old_micro_strict']:.3f} → {r['new_micro_strict']:.3f} |")
h = LC["holm_24"]
md += ["", f"- **Holm-24:** significant tests unchanged (strict {h['n_sig_old']['strict']} → {h['n_sig_new']['strict']}, fixed {h['n_sig_old']['fixed']} → {h['n_sig_new']['fixed']}); "
f"{len(h['changed'])} strict LoRA − base contrasts move (by ≤ {max(abs(c['new_diff']-c['old_diff']) for c in h['changed']):.3f}), all toward a larger LoRA advantage, none changes significance.",
f"- **Filtered-script table:** {LC['filtered_table']['n_numeric_changed']} numbers move, max |change| {LC['filtered_table']['max_abs_change']:.3f}, all on base-model (p3) rows; no significance flag flips; script rows unchanged.",
"- **Matched-yield analyses rerun on the lag labels:** the earlier analysis's analysis1 (`analysis1_lag.json`), the round-4 ranker control",
"  (`r4_control.json`: per-event, global thinning, curves, coverage, stratified) and the full-output contrasts are **identical** to the",
"  check-(c)-fixed numbers (0 of 116 / 4,536 / 396 numeric values change; curve CSV byte-identical).",
"- **Conclusion:** tightening the lag tolerance changes no contrast's significance and no conclusion; it only lowers the untuned base models' strict precision slightly (≤ 0.011).", "",
"### 4b (completed). Stratified bootstrap of the full-output contrasts",
"7B LoRA table_cite+abstain (all claims, all seeds) − script (all claims), micro, paired event bootstrap vs stratified (mission1 / mission2 / synthetic),",
"B = 2000, rng 0 (`r4_fullout.py`; `results/round4/r4_fullout_stratified.json`; identical under the lag labels). **Negative = script ahead.**", "",
"| Detector | Script | LoRA strict | script strict | Δ strict, event CI | Δ strict, stratified CI | Δ fixed, event CI | Δ fixed, stratified CI |", "|---|---|---|---|---|---|---|---|"]
tex = [r"\begin{tabular}{llll}", r"\toprule", r"Detector & Script & $\Delta$ strict (event / stratified CI) & $\Delta$ fixed (event / stratified CI) \\", r"\midrule"]
for det in ("oracle", "robust_z", "lstm_telemanom"):
    for a in ("plain", "filt_primary", "filt_k4", "filt_sign"):
        x = F[det].get(a)
        if not x: continue
        s, f_ = x["micro_strict"], x["micro_frozen"]
        md.append(f"| {DN[det]} | {AN[a]} | {s['lora7']:.3f} | {s['script']:.3f} | {d(s['event'])} | [{s['stratified']['lo']:+.3f}, {s['stratified']['hi']:+.3f}] | {d(f_['event'])} | [{f_['stratified']['lo']:+.3f}, {f_['stratified']['hi']:+.3f}] |".replace("-", "−").replace("filt−", "filt-"))
        tex.append(f"{DN[det]} & {AN[a]} & {d(s['event'], True)} / [{s['stratified']['lo']:+.3f}, {s['stratified']['hi']:+.3f}] & {d(f_['event'], True)} / [{f_['stratified']['lo']:+.3f}, {f_['stratified']['hi']:+.3f}] \\\\".replace("[-", "[$-$").replace(", -", ", $-$"))
    tex.append(r"\midrule")
tex[-1] = r"\bottomrule"; tex.append(r"\end{tabular}")
open(f"{B}/r4_table_fullout_stratified.tex", "w").write("% Round 4: full-output contrasts 7B LoRA - script (micro), event vs stratified (mission1/mission2/synthetic) bootstrap, B=2000, rng 0\n" + "\n".join(tex) + "\n")
md += ["", "Stratification never changes whether a CI excludes 0 (max endpoint shift ≈ 0.004).", ""]
open(f"{B}/ROUND4_ANALYSES.md", "a").write("\n".join(md) + "\n")
print("\n".join(md[-25:]))
