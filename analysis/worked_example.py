"""Worked example for the paper: dump, for test events under the oracle detector and table_cite+abstain, each clustered
eligible claim with its text, JSON fields, the fixed-scorer verdict and strict checks (a), (b), (c), for the plain script
(work/base_test), the prompted 7B model and the fine-tuned 7B model (work/regen_test, seed 0). Uses the frozen scorer code
unchanged (strict_scorer.Strict, run_scale.score_samples); read-only on committed outputs.
usage (the GPU server, from killtest_work): python worked_example.py OUT.json
"""
import json, os, pickle, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kill_test"))
S_SRC = str(Path(__file__).resolve().parents[1] / "code" / "src"); A = os.environ.get("TS1_INPUTS", "inputs")
sys.path.insert(0, S_SRC)
import strict_scorer as ss
import run_scale as rs, clustered_score as cs, indep_score as isp
from indep_score import norm_channel
events = json.loads(Path(f"{A}/20261215_posthoc_test_windows/w/events_used.json").read_text())
windows = pickle.loads(Path(f"{A}/20261215_posthoc_test_windows/w/windows.pkl").read_bytes())
tables = json.loads(Path(f"{A}/abl_test/evidence_tables.json").read_text())
S = ss.Strict(isp, norm_channel)
ARMS = {"plain": os.environ.get("TS1_BASE_RAW", "work/base_test") + "/raw_det_python_baseline_seed0.jsonl",
        "7B": os.environ.get("TS1_REGEN_RAW", "work/regen_test") + "/raw_Qwen2.5-7B-Instruct_seed0.jsonl",
        "7B+LoRA": os.environ.get("TS1_REGEN_RAW", "work/regen_test") + "/raw_Qwen2.5-7B-Instruct-lora-sft-v2-retrain_seed0.jsonl"}
out = defaultdict(dict)
for arm, f in ARMS.items():
    run = Path(f).parent
    index = {p["pid"]: p for p in json.loads((run / "prompts_index.json").read_text())}
    model, seed = Path(f).stem[4:].rsplit("_seed", 1)
    prompts, texts = [], []
    for line in Path(f).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line); p = dict(index[r["pid"]])
        if not (p["condition"] == "table_cite" and p["abstain"] and p["perturb"] == "none" and p["det"] == "oracle"):
            continue
        p["tol_s"] = float(windows[p["event_id"]]["tol_s"])
        prompts.append(p); s = r["samples"]; texts.append(s if isinstance(s, list) else [s])
    _, clustered = rs.score_samples(prompts, texts, events, windows, model, int(seed), max(len(t) for t in texts))
    for g, keys in clustered.items():
        for k, items in keys.items():
            it = items[0]; sc = it["score"]
            if not sc.get("eligible"):
                continue
            c = it["claim"]; eid = it["event_id"]
            rows = tables.get(f"{eid}|oracle") or []
            known = list(windows[eid]["df"].columns)
            rec = {"type": sc.get("type"), "agreement": float(it.get("agreement", 0.0)), "text": c.get("text"),
                   "fields": {x: c.get(x) for x in ("channel", "t_start", "t_end", "direction", "magnitude_z", "evidence_ids", "ordering")},
                   "fixed_ok": sc.get("fully_correct") is True, "a": S.check_a(c, rows), "b": S.check_b(c, rows), "c": S.check_c(c, known),
                   "fixed_detail": {x: sc.get(x) for x in sc if x not in ("type", "eligible")}}
            out[eid].setdefault(arm, []).append(rec)
    for eid in list(out):
        out[eid]["rows"] = tables.get(f"{eid}|oracle") or []
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print("events", len(out))
