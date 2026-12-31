"""Pre-eval sanity generation for a (LoRA-merged) model: 5 DEV prompts, check outputs parse into the claim schema.

Builds prompts exactly as run_scale.py does (same config, same reused run-2 windows), takes N table_cite+abstain,
perturb=none prompts spread over detectors/events, generates with vLLM offline (loopback env must be sourced),
n=1, T=0.7, seed 0, and writes <out>/sanity_<model>.json. Exit 0 iff >= --min-parse of N outputs parse into >= 1 claim
and none is degenerate (single repeated unit, e.g. "locklock..."); else exit 5 (the chain then skips the full eval).
DEV only; asserts split != test.

usage: python src/sanity_gen.py --config configs/run_lora_eval_v2.yaml --reuse-run runs/20261115_051645_run2_dev \
         --model Qwen2.5-7B-Instruct-lora-sft-v2 --out runs/<ts>_lora_v2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from run_scale import load_reuse, build_tables, build_prompts  # noqa: E402
from llm_claims import parse_claims, VLLMClaimWriter  # noqa: E402
from eval_health import is_degenerate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--reuse-run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--min-parse", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    assert cfg["split"] != "test", "LOCKED TEST split must not be run"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mpath = ROOT / "models" / args.model
    res = {"model": args.model, "n": args.n, "min_parse": args.min_parse}
    if not mpath.exists() or not any(mpath.glob("*.safetensors")):
        res.update({"status": "FAIL", "reason": f"merged model missing: {mpath}"})
        json.dump(res, open(out / f"sanity_{args.model}.json", "w"), indent=1)
        print("SANITY FAIL:", res["reason"])
        sys.exit(5)
    events, windows = load_reuse(Path(args.reuse_run))
    tables = build_tables(events, windows, cfg["detectors"], cfg.get("detector", {}))
    prompts = [p for p in build_prompts(events, windows, tables, cfg)
               if p["condition"] == "table_cite" and p["abstain"] and p["perturb"] == "none"]
    stride = max(1, len(prompts) // args.n)
    pick = prompts[::stride][: args.n]
    m = next((x for x in cfg["models"] if x["name"] == args.model), {})
    t0 = time.time()
    start = datetime.now(timezone.utc).isoformat()
    w = VLLMClaimWriter(str(mpath), max_model_len=m.get("max_model_len", 8192), gpu_mem=m.get("gpu_mem", 0.9), seed=0,
                        max_tokens=m.get("max_tokens", 1024), temperature=float(cfg.get("temperature", 0.7)), n=1)
    texts = w.generate([p["messages"] for p in pick])
    wall_h = (time.time() - t0) / 3600
    items = []
    for p, t in zip(pick, texts):
        cl = parse_claims(t) or []
        items.append({"pid": p["pid"], "event_id": p["event_id"], "det": p["det"], "n_claims": len(cl),
                      "claim_types": [c.get("type") for c in cl], "degenerate": is_degenerate(t), "text_head": t[:400]})
    n_ok = sum(1 for i in items if i["n_claims"] > 0)
    n_deg = sum(1 for i in items if i["degenerate"])
    ok = n_ok >= args.min_parse and n_deg == 0
    res.update({"status": "PASS" if ok else "FAIL", "n_parsed": n_ok, "n_degenerate": n_deg, "items": items, "wall_h": wall_h})
    json.dump(res, open(out / f"sanity_{args.model}.json", "w"), indent=1)
    with open(ROOT / "H200_HOURS.log", "a") as hf:
        hf.write(f"{start}\t{datetime.now(timezone.utc).isoformat()}\t{wall_h:.3f}h\tsanity_gen {args.model} n={len(pick)}\n")
    for i in items:
        print(json.dumps({k: i[k] for k in ("pid", "det", "n_claims", "claim_types", "degenerate")}), "|", i["text_head"][:160].replace("\n", " "))
    print(f"SANITY {res['status']}: parsed {n_ok}/{len(items)}, degenerate {n_deg}")
    sys.exit(0 if ok else 5)


if __name__ == "__main__":
    main()
