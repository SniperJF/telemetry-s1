"""Strict scorer with check (c) relaxed to accept onset-only sentences (CPU analysis 2 for Telemetry S1 v0.10).
Imports the frozen kill_test/strict_scorer.py unchanged and replaces only Strict.check_c for observations:
the sentence may state only the onset, i.e. every timestamp in it equals the JSON start at minute precision,
even when the JSON end differs. Every other part of check (c) (channel named, first timestamp equals JSON start,
direction word, stated z) and checks (a), (b) are unchanged. Usage: same arguments as strict_scorer.py.
"""
import sys
from pathlib import Path
KT = Path(__file__).resolve().parents[1] / "kill_test"
sys.path.insert(0, str(KT))
import strict_scorer as ss
from strict_scorer import minute, Z_RE1, Z_RE2

_orig = ss.Strict.check_c

def check_c_onsetok(self, c, known):
    ct = (c.get("type") or "").lower()
    if ct != "observation":
        return _orig(self, c, known)
    text = str(c.get("text") or "")
    p = self.isp.parse_free_text(text, known)
    ch = self.nc(c.get("channel"))
    pch = [self.nc(x) for x in p["channels"]]
    if not pch or ch not in pch:
        return False
    times = self.isp.ISO_RE.findall(text)
    if not times:
        return False
    ts, te = self.isp._ts(c.get("t_start")), self.isp._ts(c.get("t_end"))
    if ts is None:
        return False
    te = te or ts
    t0, t1 = self.isp._ts(times[0]), self.isp._ts(times[-1])
    if t0 is None or t1 is None or minute(t0) != minute(ts):
        return False
    if minute(t1) != minute(te):
        # relaxed: accept a sentence whose timestamps are all the onset
        if not all(self.isp._ts(x) is not None and minute(self.isp._ts(x)) == minute(ts) for x in times):
            return False
    if p["direction"] is not None and p["direction"] != c.get("direction"):
        return False
    zs = Z_RE1.findall(text) or Z_RE2.findall(text)
    if zs:
        try:
            mj = abs(float(c.get("magnitude_z")))
        except Exception:
            return False
        zt = abs(float(zs[0]))
        if not (abs(zt - mj) <= 0.15 or abs(zt - mj) <= 0.05 * mj):
            return False
    return True

ss.Strict.check_c = check_c_onsetok

if __name__ == "__main__":
    ss.main()
