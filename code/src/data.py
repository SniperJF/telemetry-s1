"""Data loading for telemetry_s1.

Datasets:
  * ESA-ADB (ESA Anomaly Dataset): raw mission folder with channels/<CH>.zip (pickled
    pandas DataFrame indexed by timestamp, one value column named after the channel),
    labels.csv (ID, Channel, StartTime, EndTime), anomaly_types.csv (ID, Category, ...).
    An *event* = one anomaly ID = a set of (channel, start, end) intervals.
  * OPSSAT-AD: segments.csv (channel, timestamp, value, label, segment, train, anomaly).
    Each segment is a single-channel series; event = anomalous segment.
  * AnomLLM synthetic multichannel generators (known injected anomalies).

Chronological split per mission: events are sorted by their earliest onset; the last
`test_frac` of the *time range* (not of the event count) is the LOCKED TEST split.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Event:
    event_id: str
    dataset: str
    mission: str
    category: str                      # Anomaly | Rare Event | Gap | synthetic type
    intervals: List[dict]              # [{channel, start, end}] gold per-channel intervals
    t_start: str                       # earliest onset (ISO)
    t_end: str                         # latest end (ISO)
    split: str = ""                    # train | dev | test
    meta: dict = field(default_factory=dict)

    @property
    def channels(self) -> List[str]:
        return sorted({iv["channel"] for iv in self.intervals})

    def to_json(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- ESA-ADB

def esa_list_channels(mission_dir: Path) -> List[str]:
    return sorted(p.name[:-4] for p in (mission_dir / "channels").glob("*.zip"))


def esa_load_channel(mission_dir: Path, channel: str) -> pd.Series:
    """Raw (irregularly sampled) channel as a float Series indexed by timestamp."""
    df = pd.read_pickle(mission_dir / "channels" / f"{channel}.zip")
    col = channel if channel in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").astype("float64")
    s.index = pd.to_datetime(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.name = channel
    return s


def esa_load_labels(mission_dir: Path) -> pd.DataFrame:
    labels = pd.read_csv(mission_dir / "labels.csv")
    labels["StartTime"] = pd.to_datetime(labels["StartTime"], utc=True).dt.tz_localize(None)
    labels["EndTime"] = pd.to_datetime(labels["EndTime"], utc=True).dt.tz_localize(None)
    types = pd.read_csv(mission_dir / "anomaly_types.csv")
    labels = labels.merge(types[["ID", "Category"]], on="ID", how="left")
    return labels


def esa_events(mission_dir: Path, mission: str, categories=("Anomaly",)) -> List[Event]:
    labels = esa_load_labels(mission_dir)
    events = []
    for aid, g in labels.groupby("ID", sort=False):
        cat = str(g["Category"].iloc[0])
        if categories and cat not in categories:
            continue
        ivs = [{"channel": r.Channel, "start": r.StartTime.isoformat(), "end": r.EndTime.isoformat()}
               for r in g.itertuples()]
        events.append(Event(event_id=f"{mission}:{aid}", dataset="esa_adb", mission=mission, category=cat,
                            intervals=ivs, t_start=g.StartTime.min().isoformat(), t_end=g.EndTime.max().isoformat(),
                            meta={"anomaly_id": str(aid), "n_channels": int(g.Channel.nunique())}))
    events.sort(key=lambda e: e.t_start)
    return events


class ESAMission:
    """Lazy per-channel cache with resampling to a fixed rule (zero-order hold like ESA-ADB prep)."""

    def __init__(self, mission_dir: Path, mission: str, rule: str = "60s", cache_dir: Optional[Path] = None):
        self.dir = Path(mission_dir)
        self.mission = mission
        self.rule = rule
        self.cache_dir = Path(cache_dir) if cache_dir else self.dir / f"_cache_{rule}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.channels = esa_list_channels(self.dir)
        self._mem: Dict[str, pd.Series] = {}

    def channel(self, ch: str) -> pd.Series:
        if ch in self._mem:
            return self._mem[ch]
        f = self.cache_dir / f"{ch}.parquet"
        if f.exists():
            s = pd.read_parquet(f)["value"]
        else:
            raw = esa_load_channel(self.dir, ch)
            # ESA-ADB preprocessing: monotonic (counter-like) channels 4..11 are differentiated
            try:
                n = int(ch.split("_")[1])
            except Exception:
                n = -1
            if 4 <= n <= 11:
                raw = pd.Series(np.diff(raw.values, append=raw.values[-1]), index=raw.index, name=ch)
            idx = pd.date_range(raw.index[0].floor(self.rule), raw.index[-1].ceil(self.rule), freq=self.rule)
            s = raw.reindex(raw.index.union(idx)).ffill().reindex(idx)
            s.name = "value"
            s.to_frame().to_parquet(f)
        s.name = ch
        self._mem[ch] = s
        return s

    def window(self, channels: List[str], t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
        cols = {}
        for ch in channels:
            s = self.channel(ch)
            cols[ch] = s.loc[t0:t1]
        return pd.DataFrame(cols)


# ----------------------------------------------------------------------------- OPSSAT-AD

def opssat_events(segments_csv: Path, only_anomalous=True) -> Tuple[List[Event], Dict[str, pd.DataFrame]]:
    df = pd.read_csv(segments_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
    events, series = [], {}
    for seg, g in df.groupby("segment", sort=True):
        g = g.sort_values("timestamp")
        is_anom = int(g["anomaly"].iloc[0]) == 1
        if only_anomalous and not is_anom:
            continue
        ch = str(g["channel"].iloc[0])
        series[str(seg)] = g[["timestamp", "value"]].set_index("timestamp")
        # per-sample labels give the anomalous sub-interval(s) if present, else the whole segment
        lab = (g["label"].astype(str).str.lower() == "anomaly").values
        ivs = []
        if lab.any() and not lab.all():
            ts = g["timestamp"].values
            on = None
            for i, v in enumerate(lab):
                if v and on is None:
                    on = i
                if (not v or i == len(lab) - 1) and on is not None:
                    j = i if v else i - 1
                    ivs.append({"channel": ch, "start": pd.Timestamp(ts[on]).isoformat(), "end": pd.Timestamp(ts[j]).isoformat()})
                    on = None
        if not ivs:
            ivs = [{"channel": ch, "start": g["timestamp"].iloc[0].isoformat(), "end": g["timestamp"].iloc[-1].isoformat()}]
        events.append(Event(event_id=f"opssat:{seg}", dataset="opssat_ad", mission="opssat", category="Anomaly" if is_anom else "Nominal",
                            intervals=ivs, t_start=ivs[0]["start"], t_end=ivs[-1]["end"],
                            meta={"segment": int(seg), "train_flag": int(g["train"].iloc[0]), "sampling": float(g["sampling"].iloc[0])}))
    events.sort(key=lambda e: e.t_start)
    return events, series


# ----------------------------------------------------------------------------- AnomLLM synthetic

def synthetic_events(anomllm_src: Path, kind: str, n_series: int, seed: int, n_sensors: int = 6, n_samples: int = 1000):
    """Generate multichannel synthetic series with injected anomalies using AnomLLM generators.
    Returns list of (Event, DataFrame) with an integer-second synthetic time axis starting 2020-01-01.
    kinds: point | trend | freq | range
    """
    import importlib, types
    sys.path.insert(0, str(anomllm_src / "data"))
    sys.path.insert(0, str(anomllm_src))
    if "utils" not in sys.modules:
        stub = types.ModuleType("utils")
        stub.plot_series_and_predictions = lambda *a, **k: None
        sys.modules["utils"] = stub
    syn = importlib.import_module("synthetic")
    fn = {
        "point": syn.synthetic_dataset_with_point_anomalies,
        "trend": syn.synthetic_dataset_with_trend_anomalies,
        "freq": syn.synthetic_dataset_with_frequency_anomalies,
        "range": syn.synthetic_dataset_with_out_of_range_anomalies,
    }[kind]
    out = []
    t_base = pd.Timestamp("2020-01-01")
    for i in range(n_series):
        s = seed + i
        if kind == "range":
            res = fn(number_of_sensors=n_sensors, test_size=n_samples, train_size=200, ratio_of_anomalous_sensors=0.4, seed=s)
            # returns dict with train/test arrays and intervals; normalise
            if isinstance(res, tuple):
                x, intervals = res[0], res[1]
                if isinstance(x, dict):
                    x = x.get("test", list(x.values())[-1])
            else:
                x, intervals = res["test"], res["anomaly_intervals"]
        else:
            x, intervals = fn(n_samples=n_samples, number_of_sensors=n_sensors, seed=s)
        x = np.asarray(x)
        idx = pd.date_range(t_base + pd.Timedelta(days=i), periods=len(x), freq="1s")
        chans = [f"S{k}" for k in range(x.shape[1])]
        df = pd.DataFrame(x, index=idx, columns=chans)
        # one event per series (all sensors' intervals), plus a per-interval granular list
        ivs = []
        for k, lst in enumerate(intervals):
            for (a, b) in lst:
                b = min(b, len(x) - 1)
                ivs.append({"channel": chans[k], "start": idx[a].isoformat(), "end": idx[b].isoformat()})
        if not ivs:
            continue
        ivs.sort(key=lambda d: d["start"])
        ev = Event(event_id=f"syn_{kind}:{s}", dataset="synthetic", mission=f"syn_{kind}", category=f"synthetic_{kind}",
                   intervals=ivs, t_start=min(d["start"] for d in ivs), t_end=max(d["end"] for d in ivs), split="dev",
                   meta={"seed": s, "kind": kind})
        out.append((ev, df))
    return out


# ----------------------------------------------------------------------------- splits

def chronological_split(events: List[Event], test_frac: float = 0.30, dev_frac: float = 0.25, by_count: bool = False) -> dict:
    """Assign split chronologically. by_count=False: cut at the timestamp test_frac from the end of the *time span* of
    event onsets. by_count=True: cut at the onset of the event at rank (1-test_frac) in chronological order (used when
    events are strongly clustered in time, e.g. OPSSAT-AD). train/dev are the earlier portion; dev is the later dev_frac
    of the non-test portion."""
    if not events:
        return {"cut_test": None, "cut_dev": None}
    ts = pd.to_datetime([e.t_start for e in events], format="ISO8601").sort_values()
    t_min, t_max = ts.min(), ts.max()
    if by_count:
        n = len(ts)
        i_test = int(round(n * (1 - test_frac)))
        i_dev = int(round(i_test * (1 - dev_frac)))
        cut_test = ts[min(i_test, n - 1)]
        cut_dev = ts[min(i_dev, n - 1)]
    else:
        cut_test = t_min + (t_max - t_min) * (1 - test_frac)
        cut_dev = t_min + (cut_test - t_min) * (1 - dev_frac)
    for e in events:
        t = pd.Timestamp(e.t_start)
        e.split = "test" if t >= cut_test else ("dev" if t >= cut_dev else "train")
    return {"cut_test": cut_test.isoformat(), "cut_dev": cut_dev.isoformat(),
            "n_train": sum(e.split == "train" for e in events), "n_dev": sum(e.split == "dev" for e in events),
            "n_test": sum(e.split == "test" for e in events)}


def write_split_files(events: List[Event], out_dir: Path, name: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for split in ("train", "dev", "test"):
        ids = [e.event_id for e in events if e.split == split]
        f = out_dir / f"{name}.{split}.index.json"
        f.write_text(json.dumps(ids, indent=0))
        info[split] = {"n": len(ids), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "file": str(f)}
    (out_dir / f"{name}.events.json").write_text(json.dumps([e.to_json() for e in events], indent=1))
    return info
