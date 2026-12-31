"""the authors 2026-12-30: check the per-row scoring reproduces the paper's baseline numbers, and break down the plain
script's failing claims by scorer check. usage: python error_breakdown.py rows_test.jsonl rows_dev.jsonl OUT.json"""
import json, sys
from collections import Counter, defaultdict
import numpy as np

def load(p):
    return [json.loads(l) for l in open(p)]

def dedup(rows):
    seen, out = set(), []
    for r in rows:
        k = (r["event_id"], r["det"], r["key"])
        if k in seen:
            continue
        seen.add(k); out.append(r)
    return out

def macro(rows, field):
    ev = defaultdict(list)
    for r in rows:
        if r["eligible"]:
            ev[(r["event_id"])].append(r[field])
    v = [np.mean(x) for x in ev.values()]
    return float(np.mean(v)), len(v)

def reason_frozen(r):
    if r["type"] == "temporal_relation":
        if not (r.get("tr_first_gold") and r.get("tr_then_gold")):
            return "TR: a channel is not a gold channel"
        return "TR: gold onset order not strictly earlier (tie or reversed)"
    if r.get("sc_malformed"):
        return "OBS: malformed/out-of-range window"
    if not r.get("sc_channel_ok"):
        return "OBS: channel not a gold channel"
    if not r.get("sc_interval_ok"):
        return "OBS: interval outside gold interval + tolerance"
    if not r.get("sc_dir_ok"):
        rd = r.get("sc_raw_direction")
        return f"OBS: direction disagrees with raw signal (row {r.get('row_direction')}, raw {rd})"
    return "OBS: other"

def reason_strict(r):
    if not r["frozen_ok"]:
        return "fails fixed scorer"
    fails = [x for x in ("a", "b", "c") if not r[x]]
    return "strict only: fails " + "+".join(fails)

res = {}
for path in sys.argv[1:3]:
    rows = dedup(load(path))
    split = rows[0]["split"]
    for det in ("oracle", "robust_z", "lstm_telemanom"):
        R = [r for r in rows if r["det"] == det]
        el = [r for r in R if r["eligible"]]
        fm, n = macro(R, "frozen_ok"); sm, _ = macro(R, "strict_ok")
        fail_f = [r for r in el if not r["frozen_ok"]]
        fail_s = [r for r in el if not r["strict_ok"]]
        cf = Counter(reason_frozen(r) for r in fail_f)
        cs_ = Counter(reason_strict(r) for r in fail_s)
        by_type = Counter((r["type"], r["frozen_ok"]) for r in el)
        # event-macro attribution: share of the precision shortfall (1 - macro precision) due to each reason
        ev = defaultdict(list)
        for r in el:
            ev[r["event_id"]].append(r)
        attr_f, attr_s = Counter(), Counter()
        for e, rs in ev.items():
            for r in rs:
                if not r["frozen_ok"]:
                    attr_f[reason_frozen(r)] += 1 / len(rs) / len(ev)
                if not r["strict_ok"]:
                    attr_s[reason_strict(r) if r["frozen_ok"] else reason_frozen(r)] += 1 / len(rs) / len(ev)
        res[f"{split}|{det}"] = {
            "n_events": n, "frozen_macro": fm, "strict_macro": sm, "n_eligible_claims": len(el),
            "n_fail_frozen": len(fail_f), "n_fail_strict": len(fail_s),
            "claims_by_type_ok": {f"{t}|{'ok' if ok else 'fail'}": c for (t, ok), c in by_type.items()},
            "fail_frozen_reasons": dict(cf.most_common()), "fail_strict_reasons": dict(cs_.most_common()),
            "macro_shortfall_frozen": dict(sorted(attr_f.items(), key=lambda x: -x[1])),
            "macro_shortfall_strict": dict(sorted(attr_s.items(), key=lambda x: -x[1])),
        }
        print(split, det, "n", n, "frozen %.3f strict %.3f" % (fm, sm), "eligible", len(el), "failF", len(fail_f), "failS", len(fail_s))
json.dump(res, open(sys.argv[3], "w"), indent=1)
