import json, csv, sys
from collections import defaultdict
D = sys.argv[1]; out = sys.argv[2]
agg = defaultdict(lambda: [0, 0, 0])
for a in ("filt_k1", "filt_k2", "filt_k3", "filt_k4", "filt_sign", "plain"):
    for l in open(f"{D}/claims_{a}.jsonl"):
        d = json.loads(l); k = (d["detector"], d["event_id"], a); g = agg[k]
        g[0] += 1; g[1] += d["frozen_ok"]; g[2] += d["strict_ok"]
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["detector", "event_id", "arm", "claims", "fixed_ok", "strict_ok"])
    for k in sorted(agg): w.writerow(list(k) + agg[k])
print(len(agg))
