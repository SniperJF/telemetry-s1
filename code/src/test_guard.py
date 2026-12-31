"""Locked-test guard (TEST_PREREG freeze). Every code path that may load locked-test data calls verify_or_die().

Checks (all must hold):
  1. TEST_PREREG.sha256 exists and matches sha256(TEST_PREREG.md);
  2. TEST_PREREG_SRC.sha256 (sha256sum-format manifest of src/*.py and configs/test_*.yaml written at freeze) matches the
     files on disk, and no src/*.py exists that is not in the manifest;
  3. the test index files still have the sha256 recorded in PREREG.md / SPLITS.json.
Single-run rule (once per frozen protocol): claim_test_dir() creates runs/<ts>_test/TEST_STARTED; it refuses if ANY other
runs/*_test/TEST_STARTED exists. There is no flag to override this; a second test run would need a new dated deviation.

usage: python src/test_guard.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_INDEX_SHA = {
    "mission1": "7e0ccf90e0359aa60d94609babb12be9bddb7f51c7cb4d724464dfd5c284e54d",
    "mission2": "8cf63f0be584eaf5d936f740b958af73715632ae71392cab024d8030490bbf49",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root: Path = ROOT) -> dict:
    errs = []
    pre, pre_sha, man = root / "TEST_PREREG.md", root / "TEST_PREREG.sha256", root / "TEST_PREREG_SRC.sha256"
    info = {}
    if not (pre.exists() and pre_sha.exists() and man.exists()):
        errs.append("TEST_PREREG.md / TEST_PREREG.sha256 / TEST_PREREG_SRC.sha256 missing")
    else:
        want = pre_sha.read_text().split()[0]
        got = sha256(pre)
        info["test_prereg_sha256"] = got
        if want != got:
            errs.append(f"TEST_PREREG.md sha256 {got} != frozen {want}")
        listed = set()
        for line in man.read_text().splitlines():
            if not line.strip():
                continue
            h, f = line.split(None, 1)
            f = f.strip().lstrip("*")
            listed.add(f)
            p = root / f
            if not p.exists():
                errs.append(f"manifest file missing: {f}")
            elif sha256(p) != h:
                errs.append(f"manifest mismatch: {f}")
        extra = sorted(str(p.relative_to(root)) for p in (root / "src").glob("*.py") if str(p.relative_to(root)) not in listed)
        if extra:
            errs.append(f"src files not in freeze manifest: {extra}")
        info["n_manifest_files"] = len(listed)
    for m, h in TEST_INDEX_SHA.items():
        f = root / "data" / "splits" / f"{m}.test.index.json"
        if not f.exists() or sha256(f) != h:
            errs.append(f"test index hash mismatch: {f.name}")
    info["errors"] = errs
    info["ok"] = not errs
    return info


def verify_or_die(root: Path = ROOT) -> dict:
    info = verify(root)
    if not info["ok"]:
        raise SystemExit("TEST GUARD FAILED: " + "; ".join(info["errors"]))
    return info


def claim_test_dir(test_dir: Path) -> None:
    """Mark test_dir as THE locked-test run. Refuses if another test run was ever started."""
    verify_or_die()
    others = [p.parent for p in (ROOT / "runs").glob("*_test/TEST_STARTED") if p.parent.resolve() != test_dir.resolve()]
    if others:
        raise SystemExit(f"TEST GUARD: a locked-test run already exists ({[o.name for o in others]}); test is run once only")
    test_dir.mkdir(parents=True, exist_ok=True)
    m = test_dir / "TEST_STARTED"
    if not m.exists():
        m.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                 "test_prereg_sha256": sha256(ROOT / "TEST_PREREG.md")}) + "\n")


def assert_in_claimed_test_dir(path: Path) -> Path:
    """path must be inside the (single) runs/*_test dir that holds TEST_STARTED."""
    verify_or_die()
    p = path.resolve()
    for cand in [p] + list(p.parents):
        if (cand / "TEST_STARTED").exists():
            return cand
    raise SystemExit(f"TEST GUARD: {path} is not inside a claimed runs/*_test dir")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    info = verify()
    print(json.dumps(info, indent=1))
    sys.exit(0 if info["ok"] else 2)
