"""Extend the per-channel LSTM bank to EVERY ESA mission channel (PREREG_DEVIATIONS item 16). TRAIN data only.

The v1 bank (models/lstm_telemanom) only covered channels that appeared in run-2 DEV windows; locked-test windows draw
gold + random distractor channels from all mission channels, so channels without a model would be silently skipped.
This script copies every v1 channel model unchanged (same weights/thresholds) into models/lstm_telemanom_v2 and fits the
missing channels with the identical procedure of src/train_lstm.py (samples with t < cut_dev only, TRAIN-split anomaly
intervals masked, seq_len 64, hidden 64, 2 layers, 12 epochs, batch 512, lr 1e-3, seed 0). It never opens the dev or
test index files and never reads telemetry at/after cut_dev. Channel list = all channels of the mission (data-derived,
label-independent).

usage: python src/train_lstm_ext.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from data import ESAMission  # noqa: E402
from learned_detector import ChannelLSTM, LSTMBank, BANK_V2  # noqa: E402
from train_lstm import load_cuts, train_event_intervals, mask_ok, log  # noqa: E402


def main():
    assert torch.cuda.is_available(), "GPU required for LSTM training"
    t0 = time.time()
    v1 = LSTMBank(path=ROOT / "models" / "lstm_telemanom", device="cuda")
    v2 = LSTMBank(path=BANK_V2, device="cuda")
    v2.models = {miss: dict(chs) for miss, chs in v1.models.items()}  # unchanged v1 models
    cuts = load_cuts()
    stats = []
    for mission, mdir_name in [("mission2", "ESA-Mission2"), ("mission1", "ESA-Mission1")]:
        mobj = ESAMission(ROOT / "data" / "esa_adb" / mdir_name, mission, rule="30s")
        cut = cuts[mission]
        ivs = train_event_intervals(mission)
        missing = [c for c in mobj.channels if v1.get(mission, c) is None]
        log(mission, "channels", len(mobj.channels), "in v1", len(mobj.channels) - len(missing), "to fit", len(missing))
        for ch in missing:
            t1 = time.time()
            s = mobj.channel(ch)
            s_train = s.loc[: cut - pd.Timedelta(seconds=1)]
            if s_train.notna().sum() < 500:
                stats.append({"mission": mission, "channel": ch, "ok": False, "reason": "few_points",
                              "n_train": int(s_train.notna().sum())})
                log(" skip few points", mission, ch, int(s_train.notna().sum()))
                continue
            ok = mask_ok(s_train.index, ch, ivs, cut)
            m = ChannelLSTM(seq_len=64, hidden=64, layers=2, device="cuda")
            if not m.fit(s_train, mask_ok=ok, n_seq=4000, epochs=12, batch=512, lr=1e-3, seed=0):
                stats.append({"mission": mission, "channel": ch, "ok": False, "reason": "fit_fail"})
                log(" skip fit fail", mission, ch)
                continue
            v2.add(mission, ch, m)
            stats.append({"mission": mission, "channel": ch, "ok": True, "thr": m.thr, "wall_s": time.time() - t1,
                          "n_train": int(s_train.notna().sum()), "n_ok": int(ok.sum())})
            log(f"  fit {mission} {ch} thr={m.thr:.4g}")
        mobj._mem.clear()
    v2.save()
    wall_h = (time.time() - t0) / 3600
    out = {"wall_h": wall_h, "start": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
           "end": datetime.now(timezone.utc).isoformat(), "copied_from_v1": {k: len(v) for k, v in v1.models.items()},
           "n_new_ok": sum(1 for s in stats if s.get("ok")), "n_new_fail": sum(1 for s in stats if not s.get("ok")),
           "stats": stats, "never_test": True, "never_dev_fit": True,
           "cut_source": "data/splits/SPLITS.json cut_dev; train.index.json for anomaly masks"}
    (BANK_V2 / "train_log_ext.json").write_text(json.dumps(out, indent=1, default=str))
    with open(ROOT / "H200_HOURS.log", "a") as f:
        f.write(f"{out['start']}\t{out['end']}\t{wall_h:.3f}h\tlstm_bank_v2_ext n_new_ok={out['n_new_ok']}\n")
    log("done", out["n_new_ok"], "new models", f"{wall_h:.3f}h")


if __name__ == "__main__":
    main()
