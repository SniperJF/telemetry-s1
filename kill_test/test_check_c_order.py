"""Unit tests for the temporal-relation order rule of strict check (c) (deviation 2, 2026-12-30).
run: python kill_test/test_check_c_order.py --src code/src   (or pytest with SRC env var)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("SRC") or (sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else os.path.join(HERE, "..", "code", "src"))
sys.path.insert(0, SRC); sys.path.insert(0, HERE)
import indep_score as isp
from strict_scorer import Strict
S = Strict(isp, isp.norm_channel)
KNOWN = ["channel_1", "channel_2", "channel_3"]

def tr(text, first="channel_1", then="channel_2"):
    return {"type": "temporal_relation", "text": text, "ordering": {"first": first, "then": then}, "evidence_ids": ["E1", "E2"]}

# (sentence, True if it says channel_1 happened before channel_2)
CASES = [
    ("channel_1 deviated before channel_2.", True),
    ("Before channel_2 moved, channel_1 rose.", True),
    ("channel_2 deviated before channel_1.", False),
    ("channel_1 was followed by channel_2.", True),             # passive "followed by": the subject is first
    ("The deviation in channel_1 was followed by a deviation in channel_2.", True),
    ("channel_2 was followed by channel_1.", False),
    ("channel_2 followed channel_1.", True),                    # active "followed": the object is first
    ("channel_2 follows channel_1 by about ten minutes.", True),
    ("channel_1 followed channel_2.", False),
    ("channel_1 preceded channel_2.", True),                    # active "preceded"
    ("The deviation in channel_1 precedes the deviation in channel_2.", True),
    ("channel_2 was preceded by channel_1.", True),             # passive "preceded by"
    ("channel_1 was preceded by channel_2.", False),
    ("channel_2 rose after channel_1.", True),                  # "after" between: the second-mentioned is first
    ("channel_1 rose after channel_2.", False),
    ("After channel_1 rose, channel_2 dropped.", True),         # leading "after": the first-mentioned is first
    ("After channel_2 rose, channel_1 dropped.", False),
    ("channel_1 rose, then channel_2 dropped.", True),
    ("channel_1 deviated first, and channel_2 deviated later.", True),   # no cue between: textual order
    ("channel_1 rose earlier than channel_2.", True),
    ("channel_2 rose later than channel_1.", True),
]

def test_cases():
    bad = []
    for text, c1_first in CASES:
        got = S.check_c(tr(text), KNOWN)              # claim says channel_1 first
        got_rev = S.check_c(tr(text, "channel_2", "channel_1"), KNOWN)  # claim says channel_2 first
        if got != c1_first or got_rev != (not c1_first):
            bad.append((text, c1_first, got, got_rev))
    assert not bad, bad

def test_same_channel_unchanged():
    assert S.check_c(tr("channel_1 precedes channel_1.", "channel_1", "channel_1"), KNOWN) is True

def test_missing_channel_fails():
    assert S.check_c(tr("channel_1 rose before channel_3."), KNOWN) is False

if __name__ == "__main__":
    test_cases(); test_same_channel_unchanged(); test_missing_channel_fails(); print("OK", len(CASES), "order cases")
