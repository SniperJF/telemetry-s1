"""Raw outputs of the plain copy script (kill_test/det_baseline.make_completion) in the same raw-dir format as
filtered_script.py gen, for any split (used for the development split of the round-4 script rankers).
usage: python gen_plain.py --src SRC --kt KT --events E --tables T --out RAWDIR"""
import argparse, json, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("src", "kt", "events", "tables", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.src); sys.path.insert(0, a.kt)
import det_baseline as DB
events = json.loads(Path(a.events).read_text()); tables = json.loads(Path(a.tables).read_text())
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
prompts, pid = [], 0
with (out / "raw_det_python_baseline_seed0.jsonl").open("w") as f:
    for det in ("oracle", "robust_z", "lstm_telemanom"):
        for ev in events:
            rows = tables.get(f"{ev['event_id']}|{det}") or []
            if not rows:
                continue
            text, abst = DB.make_completion(rows)
            p = {"pid": pid, "event_id": ev["event_id"], "det": det, "condition": "table_cite", "abstain": True, "perturb": "none"}
            prompts.append(p); f.write(json.dumps(dict(p, seed=0, samples=[text])) + "\n"); pid += 1
(out / "prompts_index.json").write_text(json.dumps(prompts, indent=0)); print("items", pid)
