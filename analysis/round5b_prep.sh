#!/bin/bash
# 2026-12-30, round 5b: 7B LoRA dev claims from the Dec 15 ablation dev run (abl_dev; same evidence tables as the script
# rankers' dev data; includes the test-time detector lstm_telemanom) + row features; detector provenance comparison (CPU, a GPU server)
set -u
cd "$(dirname "$0")/.."   # release root
P="nice -n 15 ${PYTHON:-python3}"; S=code/src; KT=kill_test
I=${INPUTS:-inputs}/telemetry_s1_repro_20261123/proj/runs; DW=$I/20261123_devcheck_windows/w; DR=$I/20261123_devcheck_7B
DT=${INPUTS:-inputs}/telemetry_s1_ablations_20261215/work/runs/abl_dev/evidence_tables.json
M=Qwen2.5-7B-Instruct-lora-sft-v2-retrain; O=${OUT5B:-r5b_out}; mkdir -p $O; rm -f $O/DONE $O/FAILED
run() { "$@" >> $O/log.txt 2>&1 || echo "FAILED: $*" >> $O/FAILED; }
run $P analysis/lora_claims.py --src $S --kt $KT --run ${ABL_DEV:-r5b_out/abl_dev_7b} --events $DW/events_used.json --windows $DW/windows.pkl --tables $DT --model $M --cond table_cite+abstain --out $O/lora_abldev_claims.jsonl
run $P analysis/ranker_feats.py --claims $O/lora_abldev_claims.jsonl --tables $DT --events $DW/events_used.json --out $O/feat_abldev_lora7.jsonl
$P - $DR/evidence_tables.json $DT > $O/provenance.json 2>> $O/log.txt <<'PY'
import json, sys
dc = json.load(open(sys.argv[1])); ab = json.load(open(sys.argv[2]))
def rows(T, det): return {k.split("|")[0]: v for k, v in T.items() if k.endswith("|" + det)}
def sig(rs): return sorted((r["channel"], round(float(r.get("t_start", 0) if not isinstance(r.get("t_start"), str) else 0), 1), r.get("start"), r.get("end"), round(float(r["peak_z"]), 2)) for r in rs)
out = {}
for a, b in [(("devcheck", "lstm_static"), ("abl_dev", "lstm_static")), (("devcheck", "lstm_static"), ("abl_dev", "lstm_telemanom")), (("abl_dev", "lstm_static"), ("abl_dev", "lstm_telemanom")), (("devcheck", "oracle"), ("abl_dev", "oracle")), (("devcheck", "robust_z"), ("abl_dev", "robust_z"))]:
    A = rows(dc if a[0] == "devcheck" else ab, a[1]); Bt = rows(dc if b[0] == "devcheck" else ab, b[1])
    ev = sorted(set(A) & set(Bt)); same = sum(sig(A[e]) == sig(Bt[e]) for e in ev)
    na = sum(len(A[e]) for e in ev); nb = sum(len(Bt[e]) for e in ev)
    out[f"{a[0]}:{a[1]} vs {b[0]}:{b[1]}"] = {"events_a": len(A), "events_b": len(Bt), "common": len(ev), "identical_tables": same, "rows_a": na, "rows_b": nb}
out["devcheck_detectors"] = sorted({k.split("|")[1] for k in dc}); out["abl_dev_detectors"] = sorted({k.split("|")[1] for k in ab})
ex = next(iter(ab.values()))[0] if ab else {}; out["row_fields"] = sorted(ex)
print(json.dumps(out, indent=1))
PY
touch $O/DONE
