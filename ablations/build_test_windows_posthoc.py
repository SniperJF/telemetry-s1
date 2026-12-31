"""POST-HOC TEST-SPLIT window rebuild for the Telemetry S1 revision ablations (Dec 15, 2026; the plan was approved; the
revision plan with "go"). This is NOT a new locked test and does not change any locked-test outcome.

The locked-test windows (runs/20261118_204524_test) were lost with the cloud GPU instance. The frozen builder
(src/build_windows.py --locked-test) refuses a second locked-test run by design, and RECIPE.md asks for a clearly
labelled post-hoc path instead of bypassing the guard. This script is that path:
  * it runs the frozen guard's verification (test_guard.verify_or_die: prereg hash, 44-file src manifest, test index hashes);
  * it builds the windows with the frozen run.make_items(cfg, rng, allow_locked_test=True) and configs/test_windows.yaml,
    exactly as build_windows.py does, with the same seeding;
  * it never calls claim_test_dir and never writes TEST_STARTED; output goes to a directory named *_posthoc_test_windows
    outside any claimed test dir, with a POSTHOC_NOT_LOCKED_TEST.txt marker.
usage (from the work root): python ../code/build_test_windows_posthoc.py --out runs/20261215_posthoc_test_windows/w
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

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import test_guard  # noqa: E402
from run import make_items, log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/test_windows.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    assert "posthoc" in str(out) and not str(out).rstrip("/").endswith("_test"), "output must be a labelled post-hoc dir"
    info = test_guard.verify_or_die()
    cfg = yaml.safe_load(open(args.config))
    assert cfg["split"] == "test"
    out.mkdir(parents=True, exist_ok=False)
    (out / "POSTHOC_NOT_LOCKED_TEST.txt").write_text(
        "Post-hoc rebuild of the locked-test windows for revision ablations (Dec 15, 2026). Not a locked-test run.\n"
        + json.dumps(info, indent=1) + "\n")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    rng = random.Random(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    items = make_items(cfg, rng, allow_locked_test=True)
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
    (out / "windows_summary.json").write_text(json.dumps({"n_items": len(items), "by_dataset_mission": by, "split": cfg["split"],
                                                         "posthoc": True}, indent=1))
    log("wrote", out, by)


if __name__ == "__main__":
    main()
