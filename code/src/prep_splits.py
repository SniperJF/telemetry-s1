"""Compute and freeze chronological splits (train/dev/LOCKED TEST) per mission. Writes data/splits/*.index.json + sha256."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import esa_events, opssat_events, chronological_split, write_split_files, esa_list_channels

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "data" / "splits"
info = {}
for mdir, name in [(ROOT / "data/esa_adb/ESA-Mission2", "mission2"), (ROOT / "data/esa_adb/ESA-Mission1", "mission1")]:
    if not (mdir / "labels.csv").exists():
        print("missing", mdir); continue
    chs = set(esa_list_channels(mdir))
    evs = esa_events(mdir, name, categories=("Anomaly", "Rare Event"))
    evs = [e for e in evs if any(iv["channel"] in chs for iv in e.intervals)]
    cuts = chronological_split(evs, test_frac=0.30, dev_frac=0.25)
    info[name] = {"cuts": cuts, "files": write_split_files(evs, out, name), "n_events_total": len(evs),
                  "t_first": evs[0].t_start, "t_last": evs[-1].t_start}
seg = ROOT / "data/opssat_ad/segments.csv"
if seg.exists():
    evs, _ = opssat_events(seg)
    cuts = chronological_split(evs, test_frac=0.30, dev_frac=0.25, by_count=True)
    info["opssat"] = {"cuts": cuts, "files": write_split_files(evs, out, "opssat"), "n_events_total": len(evs), "t_first": evs[0].t_start, "t_last": evs[-1].t_start, "by_count": True}
json.dump(info, open(out / "SPLITS.json", "w"), indent=1)
print(json.dumps(info, indent=1))
