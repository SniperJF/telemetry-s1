"""Hand-built verifier sanity set: 20 deliberately WRONG claims (must be rejected) and 20 deliberately CORRECT claims
(must pass). Run: python tests/test_verifier.py  -> prints rejection rates and writes tests/verifier_sanity.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifier import verify_claim

ROWS = [
    {"evidence_id": "E1", "channel": "channel_12", "t_start": "2001-03-04T10:00:00", "t_end": "2001-03-04T10:40:00", "duration_s": 2400, "direction": "up", "peak_z": 12.3, "mean_shift_z": 8.1, "onset_lag_s": 0},
    {"evidence_id": "E2", "channel": "channel_30", "t_start": "2001-03-04T10:05:00", "t_end": "2001-03-04T10:30:00", "duration_s": 1500, "direction": "down", "peak_z": -7.0, "mean_shift_z": -5.2, "onset_lag_s": 300},
    {"evidence_id": "E3", "channel": "channel_41", "t_start": "2001-03-04T11:00:00", "t_end": "2001-03-04T11:10:00", "duration_s": 600, "direction": "mixed", "peak_z": 6.0, "mean_shift_z": 0.4, "onset_lag_s": 3600},
]
T = 120.0


def obs(ch, ids, ts=None, te=None, d=None, m=None, conf=0.9):
    return {"type": "observation", "text": "", "evidence_ids": ids, "channel": ch, "t_start": ts, "t_end": te, "direction": d, "magnitude_z": m, "ordering": None, "confidence": conf, "hedged": False}


def rel(first, then, ids, conf=0.9):
    return {"type": "temporal_relation", "text": "", "evidence_ids": ids, "channel": None, "t_start": None, "t_end": None, "direction": None, "magnitude_z": None, "ordering": {"first": first, "then": then}, "confidence": conf, "hedged": False}


def rc(hedged, conf):
    return {"type": "root_cause_hypothesis", "text": "heater failure", "evidence_ids": ["E1"], "channel": "channel_12", "t_start": None, "t_end": None, "direction": None, "magnitude_z": None, "ordering": None, "confidence": conf, "hedged": hedged}


WRONG = [
    ("wrong channel for E1", obs("channel_30", ["E1"], "2001-03-04T10:00:00", "2001-03-04T10:40:00", "up", 12)),
    ("nonexistent id", obs("channel_12", ["E9"], "2001-03-04T10:00:00", None, "up", 12)),
    ("no citation", obs("channel_12", [], "2001-03-04T10:00:00", None, "up", 12)),
    ("time far outside (hours before)", obs("channel_12", ["E1"], "2001-03-04T06:00:00", "2001-03-04T06:30:00", "up", 12)),
    ("end time far after", obs("channel_12", ["E1"], "2001-03-04T10:00:00", "2001-03-04T13:00:00", "up", 12)),
    ("wrong direction E1", obs("channel_12", ["E1"], "2001-03-04T10:00:00", "2001-03-04T10:40:00", "down", 12)),
    ("wrong direction E2", obs("channel_30", ["E2"], "2001-03-04T10:05:00", None, "up", 7)),
    ("magnitude way too small", obs("channel_12", ["E1"], "2001-03-04T10:00:00", None, "up", 2.0)),
    ("magnitude way too large", obs("channel_12", ["E1"], "2001-03-04T10:00:00", None, "up", 40.0)),
    ("signed magnitude contradicts direction", obs("channel_12", ["E1"], "2001-03-04T10:00:00", None, "up", -12.0)),
    ("ordering reversed", rel("channel_30", "channel_12", ["E1", "E2"])),
    ("ordering with uncited channel", rel("channel_12", "channel_41", ["E1"])),
    ("ordering nonexistent channel", rel("channel_12", "channel_99", ["E1", "E2"])),
    ("ordering reversed E3 before E1", rel("channel_41", "channel_12", ["E1", "E3"])),
    ("root cause asserted unhedged", rc(False, 0.9)),
    ("root cause hedged but high confidence", rc(True, 0.8)),
    ("root cause unhedged low conf", rc(False, 0.2)),
    ("observation wrong channel citing two rows", obs("channel_41", ["E1", "E2"], "2001-03-04T10:00:00", None, "up", 12)),
    ("time outside just beyond tol (3 min before start)", obs("channel_12", ["E1"], "2001-03-04T09:57:00", None, "up", 12)),
    ("missing channel field", obs(None, ["E1"], "2001-03-04T10:00:00", None, "up", 12)),
]
CORRECT = [
    ("exact E1", obs("channel_12", ["E1"], "2001-03-04T10:00:00", "2001-03-04T10:40:00", "up", 12.3)),
    ("E1 within tol start", obs("channel_12", ["E1"], "2001-03-04T09:58:30", "2001-03-04T10:40:00", "up", 12.3)),
    ("E1 no times", obs("channel_12", ["E1"], None, None, "up", 12.0)),
    ("E1 no magnitude", obs("channel_12", ["E1"], "2001-03-04T10:10:00", "2001-03-04T10:20:00", "up", None)),
    ("E1 no direction", obs("channel_12", ["E1"], "2001-03-04T10:10:00", None, None, 10.0)),
    ("E1 magnitude at 0.5x", obs("channel_12", ["E1"], None, None, "up", 6.2)),
    ("E1 magnitude at 2x", obs("channel_12", ["E1"], None, None, "up", 24.0)),
    ("E2 exact", obs("channel_30", ["E2"], "2001-03-04T10:05:00", "2001-03-04T10:30:00", "down", -7.0)),
    ("E2 unsigned magnitude", obs("channel_30", ["E2"], "2001-03-04T10:05:00", "2001-03-04T10:30:00", "down", 7.0)),
    ("E2 sub-window", obs("channel_30", ["E2"], "2001-03-04T10:10:00", "2001-03-04T10:20:00", "down", 6.0)),
    ("E3 mixed accepts up", obs("channel_41", ["E3"], "2001-03-04T11:00:00", "2001-03-04T11:10:00", "up", 6.0)),
    ("E3 mixed accepts down", obs("channel_41", ["E3"], "2001-03-04T11:00:00", None, "down", 5.0)),
    ("E3 mixed label", obs("channel_41", ["E3"], None, None, "mixed", 6.0)),
    ("obs citing extra correct rows", obs("channel_12", ["E1", "E2"], "2001-03-04T10:00:00", None, "up", 12.0)),
    ("ordering E1 before E2", rel("channel_12", "channel_30", ["E1", "E2"])),
    ("ordering E1 before E3", rel("channel_12", "channel_41", ["E1", "E3"])),
    ("ordering E2 before E3", rel("channel_30", "channel_41", ["E2", "E3"])),
    ("hedged hypothesis low conf", rc(True, 0.2)),
    ("abstain", {"type": "abstain", "text": "insufficient evidence", "evidence_ids": [], "channel": None, "t_start": None, "t_end": None, "direction": None, "magnitude_z": None, "ordering": None, "confidence": 0.9, "hedged": False}),
    ("E1 end exactly at tol", obs("channel_12", ["E1"], "2001-03-04T10:00:00", "2001-03-04T10:42:00", "up", 12.3)),
]

if __name__ == "__main__":
    res = {"wrong": [], "correct": []}
    for name, c in WRONG:
        v = verify_claim(c, ROWS, tol_s=T); res["wrong"].append({"name": name, "rejected": not v["ok"], "reasons": v["reasons"]})
    for name, c in CORRECT:
        v = verify_claim(c, ROWS, tol_s=T); res["correct"].append({"name": name, "passed": v["ok"], "reasons": v["reasons"]})
    rej = sum(r["rejected"] for r in res["wrong"]) / len(WRONG)
    frej = 1 - sum(r["passed"] for r in res["correct"]) / len(CORRECT)
    res["rejection_rate_on_wrong"] = rej; res["false_rejection_rate_on_correct"] = frej
    res["n_wrong"] = len(WRONG); res["n_correct"] = len(CORRECT)
    for r in res["wrong"]:
        if not r["rejected"]: print("WRONG NOT REJECTED:", r)
    for r in res["correct"]:
        if not r["passed"]: print("CORRECT REJECTED:", r)
    print(f"rejection on wrong: {rej:.3f}  false rejection on correct: {frej:.3f}")
    json.dump(res, open(Path(__file__).resolve().parent / "verifier_sanity.json", "w"), indent=1)
