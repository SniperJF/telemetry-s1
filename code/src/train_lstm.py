"""Train per-channel LSTM detectors on TRAIN-split telemetry only.

Never reads locked test indices or timestamps >= cut_dev.
Saves models/lstm_telemanom/bank.pt and a train log.

usage: python src/train_lstm.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from data import ESAMission, esa_events, synthetic_events  # noqa: E402
from learned_detector import ChannelLSTM, LSTMBank  # noqa: E402


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def load_cuts():
    info = json.loads((ROOT / "data" / "splits" / "SPLITS.json").read_text())
    return {k: pd.Timestamp(v["cuts"]["cut_dev"]) for k, v in info.items() if "cuts" in v}


def train_event_intervals(mission: str):
    """Gold intervals of TRAIN-split events only, for masking."""
    ids = set(json.loads((ROOT / "data" / "splits" / f"{mission}.train.index.json").read_text()))
    # events file has all events with splits assigned
    evs = json.loads((ROOT / "data" / "splits" / f"{mission}.events.json").read_text())
    ivs = []
    for e in evs:
        if e["event_id"] not in ids:
            continue
        for iv in e["intervals"]:
            ivs.append((iv["channel"], pd.Timestamp(iv["start"]), pd.Timestamp(iv["end"])))
    return ivs


def mask_ok(index: pd.DatetimeIndex, channel: str, ivs, cut_dev: pd.Timestamp) -> np.ndarray:
    ok = np.asarray(index < cut_dev)
    for ch, a, b in ivs:
        if ch != channel:
            continue
        ok &= ~((index >= a) & (index <= b))
    return ok


def channels_needed():
    """Channels that appear in run-2 windows (what we will score) plus a few extras."""
    run = ROOT / "runs" / "20261115_051645_run2_dev" / "events_used.json"
    by = {"mission1": set(), "mission2": set()}
    if run.exists():
        for e in json.loads(run.read_text()):
            m = e.get("mission")
            if m in by:
                by[m].update(e.get("window_channels") or [])
                by[m].update(iv["channel"] for iv in e.get("intervals") or [])
    return by


def train_esa(bank: LSTMBank, device: str):
    cuts = load_cuts()
    need = channels_needed()
    stats = []
    for mission, mdir_name in [("mission2", "ESA-Mission2"), ("mission1", "ESA-Mission1")]:
        mdir = ROOT / "data" / "esa_adb" / mdir_name
        mission_obj = ESAMission(mdir, mission, rule="30s")
        cut = cuts[mission]
        ivs = train_event_intervals(mission)
        chans = sorted(need[mission] & set(mission_obj.channels))
        log(mission, "channels", len(chans), "cut_dev", cut.isoformat())
        for i, ch in enumerate(chans):
            t0 = time.time()
            s = mission_obj.channel(ch)
            s_train = s.loc[: cut - pd.Timedelta(seconds=1)]
            if s_train.notna().sum() < 500:
                log(" skip few points", mission, ch, int(s_train.notna().sum()))
                stats.append({"mission": mission, "channel": ch, "ok": False, "reason": "few_points"})
                continue
            ok = mask_ok(s_train.index, ch, ivs, cut)
            m = ChannelLSTM(seq_len=64, hidden=64, layers=2, device=device)
            fitted = m.fit(s_train, mask_ok=ok, n_seq=4000, epochs=12, batch=512, lr=1e-3, seed=0)
            if not fitted:
                log(" skip fit fail", mission, ch)
                stats.append({"mission": mission, "channel": ch, "ok": False, "reason": "fit_fail"})
                continue
            bank.add(mission, ch, m)
            stats.append({"mission": mission, "channel": ch, "ok": True, "thr": m.thr,
                          "mean": m.mean, "std": m.std, "wall_s": time.time() - t0,
                          "n_train": int(s_train.notna().sum()), "n_ok": int(ok.sum())})
            if (i + 1) % 5 == 0 or i == 0:
                log(f"  {mission} {i+1}/{len(chans)} {ch} thr={m.thr:.4g} {time.time()-t0:.1f}s")
            if (i + 1) % 10 == 0:
                torch.cuda.empty_cache()
        # free per-mission parquet mem
        mission_obj._mem.clear()
    return stats


def train_synthetic(bank: LSTMBank, device: str):
    """Disjoint synthetic TRAIN series (seeds 5000-5029), never the eval seed=1000 set."""
    log("synthetic train series seeds 5000-5029")
    src = ROOT / "third_party" / "AnomLLM" / "src"
    # concatenate per sensor across series, using only pre-onset samples (nominal prefix)
    per_ch = {f"S{k}": [] for k in range(6)}
    n_series = 0
    for kind in ("point", "trend", "range", "freq"):
        for e, df in synthetic_events(src, kind, n_series=8, seed=5000, n_sensors=6, n_samples=1000):
            t_s = pd.Timestamp(e.t_start)
            base = df.loc[: t_s - pd.Timedelta(seconds=1)]
            if len(base) < 80:
                continue
            n_series += 1
            for ch in df.columns:
                per_ch.setdefault(ch, []).append(base[ch].astype("float64"))
    log("synthetic train pieces", n_series)
    stats = []
    for ch, pieces in per_ch.items():
        if not pieces:
            continue
        s = pd.concat(pieces, axis=0)
        # unique RangeIndex
        s.index = pd.date_range("2019-01-01", periods=len(s), freq="1s")
        m = ChannelLSTM(seq_len=64, hidden=64, layers=2, device=device)
        fitted = m.fit(s, mask_ok=None, n_seq=4000, epochs=12, batch=512, lr=1e-3, seed=0)
        if not fitted:
            stats.append({"mission": "synthetic", "channel": ch, "ok": False})
            continue
        # register under each syn_* mission name used by events
        for miss in ("syn_point", "syn_trend", "syn_range", "syn_freq", "synthetic"):
            bank.add(miss, ch, m)
        stats.append({"mission": "synthetic", "channel": ch, "ok": True, "thr": m.thr,
                      "mean": m.mean, "std": m.std, "n_train": int(s.notna().sum())})
        log("  syn", ch, "thr", m.thr)
    return stats


def main():
    assert torch.cuda.is_available(), "GPU required for LSTM training"
    t0 = time.time()
    device = "cuda"
    bank = LSTMBank(device=device)
    stats = train_esa(bank, device)
    stats += train_synthetic(bank, device)
    bank.save()
    wall_h = (time.time() - t0) / 3600
    out = {
        "wall_h": wall_h,
        "start": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "end": datetime.now(timezone.utc).isoformat(),
        "n_ok": sum(1 for s in stats if s.get("ok")),
        "n_fail": sum(1 for s in stats if not s.get("ok")),
        "stats": stats,
        "cut_source": "data/splits/SPLITS.json cut_dev; train.index.json for anomaly masks",
        "never_test": True,
        "never_dev_fit": True,
    }
    (ROOT / "models" / "lstm_telemanom" / "train_log.json").write_text(json.dumps(out, indent=1, default=str))
    with open(ROOT / "H200_HOURS.log", "a") as f:
        f.write(f"{out['start']}\t{out['end']}\t{wall_h:.3f}h\tlstm_telemanom_train n_ok={out['n_ok']}\n")
    log("done", out["n_ok"], "models", f"{wall_h:.3f}h")


if __name__ == "__main__":
    main()
