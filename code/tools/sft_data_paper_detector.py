"""Regenerate the LoRA SFT data the way the paper's Nov 15 2026 run did (diagnostic / paper-faithful variant).

The paper's SFT data was generated on 2026-11-15, BEFORE PREREG_DEVIATIONS item 16 (2026-11-18). At that time the
detector named "lstm_telemanom" was the static-threshold LSTM detector (now called "lstm_static") scored with the v1 LSTM
bank (models/lstm_telemanom). The frozen code now uses "lstm_telemanom" for the faithful Telemanom NDT detector with the
v2 bank. This wrapper builds the "lstm_telemanom" tables with lstm_static + bank v1 and keeps the "lstm_telemanom" label,
then runs src/sft_data.py unchanged. No frozen file is modified.
usage: python tools/sft_data_paper_detector.py --config configs/sft_train.yaml --out <dir> [--device cpu|cuda]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
dev = "cuda"
if "--device" in sys.argv:
    i = sys.argv.index("--device"); dev = sys.argv[i + 1]; del sys.argv[i:i + 2]
import learned_detector
learned_detector.LSTMBank.__init__.__defaults__ = (None, dev)
learned_detector.BANK_V2 = ROOT / "models" / "lstm_telemanom"      # v1 bank, as on 2026-11-15
import run_scale, sft_data
_orig = run_scale.build_tables

def build_tables_paper(events, windows, detectors, det_cfg, resid_cache=None):
    mapped = ["lstm_static" if d == "lstm_telemanom" else d for d in detectors]
    t = _orig(events, windows, mapped, det_cfg, resid_cache)
    return {(e, "lstm_telemanom" if d == "lstm_static" else d): v for (e, d), v in t.items()}

sft_data.build_tables = build_tables_paper
sft_data.main()
