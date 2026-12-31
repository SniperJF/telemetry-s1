"""Deterministic Python baseline for the Telemetry S1 kill test (CPU only, no ML, no gold labels).

For every (event, detector) evidence table with >= 1 row (the same items that get a table_cite prompt in run_scale.py),
emit ONE completion in the exact JSON schema the LLM is asked for (llm_claims.SCHEMA_TEXT):
  * one "observation" claim per evidence row, copying the row: channel, t_start, t_end (second precision, as the table is
    rendered to the LLM), direction, magnitude_z = row peak_z; evidence_ids = [that row's id];
  * one "temporal_relation" claim "first-onset row's channel precedes the next distinct channel's onset", citing both rows,
    only if the two rows have strictly different onsets;
  * abstention rule (fixed a priori, no gold, no tuning): a row is WEAK if |peak_z| < 3.0. If the table is empty or every
    row is weak, emit only an abstain claim ("no checkable deviation") + the root-cause abstain.
    Otherwise also emit the root-cause abstain claim (telemetry cannot establish a physical root cause), as the SFT targets do.
The output is written as raw_<model>_seed0.jsonl records in the run_scale.py raw format with n_samples = 1, so the frozen
scorer path (run_scale.score_samples -> clustered_score) can score it unchanged.

usage: python det_baseline.py --events E.json --windows windows.pkl --tables evidence_tables.json --detectors d1,d2 --out DIR
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

WEAK_ABS_PEAK_Z = 3.0
MODEL_NAME = "det_python_baseline"
DIR_WORD = {"up": "rose", "down": "dropped", "mixed": "moved in both directions"}


def fmt_t(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


def _claim(**kw):
    base = {"type": None, "text": "", "evidence_ids": [], "channel": None, "t_start": None, "t_end": None,
            "direction": None, "magnitude_z": None, "ordering": None, "confidence": 0.9, "hedged": False}
    base.update(kw)
    return base


RC_ABSTAIN = "The telemetry evidence is insufficient to attribute a physical root cause."


def make_completion(rows):
    strong = [r for r in rows if abs(float(r["peak_z"])) >= WEAK_ABS_PEAK_Z]
    claims = []
    if not strong:
        claims.append(_claim(type="abstain", hedged=True,
                             text="The evidence rows show no deviation strong enough to support a checkable observation; abstaining."))
        claims.append(_claim(type="abstain", hedged=True, text=RC_ABSTAIN))
        return json.dumps({"claims": claims}), True
    for r in rows:
        d = r["direction"] if r["direction"] in DIR_WORD else "mixed"
        claims.append(_claim(type="observation",
                             text=f"{r['channel']} {DIR_WORD[d]} between {fmt_t(r['t_start'])} and {fmt_t(r['t_end'])} "
                                  f"(peak z {float(r['peak_z']):.1f}).",
                             evidence_ids=[r["evidence_id"]], channel=r["channel"],
                             t_start=fmt_t(r["t_start"]), t_end=fmt_t(r["t_end"]),
                             direction=d, magnitude_z=float(r["peak_z"]), confidence=0.9))
    order = sorted(rows, key=lambda r: (pd.Timestamp(r["t_start"]), r["channel"]))
    first = order[0]
    nxt = next((r for r in order[1:] if r["channel"] != first["channel"]), None)
    if nxt is not None and pd.Timestamp(first["t_start"]) < pd.Timestamp(nxt["t_start"]):
        claims.append(_claim(type="temporal_relation",
                             text=f"The deviation in {first['channel']} precedes the deviation in {nxt['channel']}.",
                             evidence_ids=[first["evidence_id"], nxt["evidence_id"]],
                             ordering={"first": first["channel"], "then": nxt["channel"]}, confidence=0.8))
    claims.append(_claim(type="abstain", hedged=True, text=RC_ABSTAIN))
    return json.dumps({"claims": claims}), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--detectors", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events = json.loads(Path(a.events).read_text())
    windows = pickle.loads(Path(a.windows).read_bytes())
    tables = json.loads(Path(a.tables).read_text())
    prompts, raw, stats = [], [], {}
    pid = 0
    for det in a.detectors.split(","):
        n_items = n_abst = 0
        for ev in events:
            eid = ev["event_id"]
            rows = tables.get(f"{eid}|{det}") or []
            if not rows:
                continue  # run_scale.build_prompts skips table_cite prompts for empty tables
            text, abst = make_completion(rows)
            p = {"pid": pid, "event_id": eid, "det": det, "condition": "table_cite", "abstain": True, "perturb": "none"}
            prompts.append(p)
            raw.append(dict(p, seed=0, samples=[text]))
            pid += 1
            n_items += 1
            n_abst += int(abst)
        stats[det] = {"items": n_items, "weak_evidence_abstentions": n_abst}
    (out / "prompts_index.json").write_text(json.dumps(prompts, indent=0))
    with (out / f"raw_{MODEL_NAME}_seed0.jsonl").open("w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    (out / "baseline_stats.json").write_text(json.dumps({"weak_abs_peak_z": WEAK_ABS_PEAK_Z, "by_detector": stats}, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
