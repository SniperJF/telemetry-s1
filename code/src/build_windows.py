"""Build event windows (events_used.json + windows.pkl + config.yaml) with run.make_items -- the event construction used for
DEV (run 2 -> reused by the scale run): same datasets block, seed, gold cap, distractors, pre/post/max window, tolerances.

DEV:   python src/build_windows.py --config configs/smoke_dev_windows.yaml --out runs/<ts>_smoke/windows
TEST:  python src/build_windows.py --config configs/test_windows.yaml --out runs/<ts>_test/windows --locked-test
       (--locked-test verifies TEST_PREREG + src manifest and claims runs/<ts>_test as the single locked-test run).
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from run import make_items, log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--locked-test", action="store_true")
    ap.add_argument("--max-per-dataset", type=int, default=None, help="DEV smoke only: cap events per dataset block")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = Path(args.out)
    if cfg["split"] == "test":
        assert args.locked_test, "split=test requires --locked-test"
        assert args.max_per_dataset is None, "no subsetting of the locked test"
        import test_guard
        test_guard.claim_test_dir(out.parent)
    else:
        assert not args.locked_test, "--locked-test only with split=test"
        if args.max_per_dataset:
            for ds in cfg["datasets"]:
                if ds["type"] == "esa":
                    ds["n_events"] = min(ds.get("n_events", 20), args.max_per_dataset)
                elif ds["type"] == "synthetic":
                    ds["n_series"] = min(ds.get("n_series", 10), max(1, args.max_per_dataset // max(1, len(ds.get("kinds", [1])))))
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    rng = random.Random(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    items = make_items(cfg, rng, allow_locked_test=(cfg["split"] == "test" and args.locked_test))
    log(f"{len(items)} events/items")
    ev = []
    for it in items:
        d = {**it["event"].to_json(), "window_channels": it["window_channels"], "gold_in_window": it["gold_intervals"],
             "window": [it["df"].index[0].isoformat(), it["df"].index[-1].isoformat()], "n_samples": int(len(it["df"]))}
        d["split"] = cfg["split"]
        ev.append(d)
    json.dump(ev, open(out / "events_used.json", "w"), indent=1)
    win = {it["event"].event_id: {"df": it["df"], "baseline_end": it["baseline_end"], "tol_s": float(it["tol_s"]),
                                  "window_channels": list(it["window_channels"]), "gold_in_window": it["gold_intervals"]}
           for it in items}
    (out / "windows.pkl").write_bytes(pickle.dumps(win, protocol=pickle.HIGHEST_PROTOCOL))
    by = {}
    for e in ev:
        by[e.get("dataset") + ":" + str(e.get("mission"))] = by.get(e.get("dataset") + ":" + str(e.get("mission")), 0) + 1
    (out / "windows_summary.json").write_text(json.dumps({"n_items": len(items), "by_dataset_mission": by, "split": cfg["split"]}, indent=1))
    log("wrote", out, by)


if __name__ == "__main__":
    main()
