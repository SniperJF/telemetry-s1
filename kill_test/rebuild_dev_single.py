"""Rebuild run_scale-format raw files from the surviving DEV per-claim outputs (claims.jsonl of the early
single-generation dev runs run2_dev (oracle, robust_z) and lstm_dev (labelled lstm_telemanom = lstm_static, item 16)).
Each (model, pid) becomes one sample: {"claims": [parsed claim dicts in stored order]}. n_samples = 1.
Secondary comparison only: these are not the paper's 8-sample scale/LoRA runs."""
import json, sys
from collections import defaultdict
from pathlib import Path

src_dirs = sys.argv[1:-1]
out = Path(sys.argv[-1]); out.mkdir(parents=True, exist_ok=True)
prompts = {}
by_model = defaultdict(lambda: defaultdict(list))
for d in src_dirs:
    d = Path(d)
    for line in (d / "prompts.jsonl").read_text().splitlines():
        p = json.loads(line)
        key = (d.name, p["pid"])
        prompts[key] = p
    for line in (d / "claims.jsonl").read_text().splitlines():
        c = json.loads(line)
        by_model[c["model"]][(d.name, c["pid"])].append(c["claim"])
index = []
pid_map = {}
for i, key in enumerate(sorted(prompts)):
    p = prompts[key]
    pid_map[key] = i
    index.append({"pid": i, "event_id": p["event_id"], "det": p["det"], "condition": p["condition"],
                  "abstain": p["abstain"], "perturb": p["perturb"]})
(out / "prompts_index.json").write_text(json.dumps(index))
for model, dd in by_model.items():
    with (out / f"raw_{model}_devsingle_seed0.jsonl").open("w") as f:
        for key in sorted(prompts):
            claims = dd.get(key)
            if claims is None:
                continue
            p = prompts[key]
            f.write(json.dumps({"pid": pid_map[key], "event_id": p["event_id"], "det": p["det"], "condition": p["condition"],
                                "abstain": p["abstain"], "perturb": p["perturb"], "seed": 0,
                                "samples": [json.dumps({"claims": claims})]}) + "\n")
    print(model, len(dd))
