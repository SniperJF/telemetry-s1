"""Learned anomaly detectors trained ONLY on the chronological TRAIN split.

Never fits on dev or locked test. cut_dev timestamps come from data/splits/SPLITS.json.

Two scoring modes on the same per-channel 1-step LSTM forecasters (bank trained on TRAIN only):

lstm_static  (= what the dev scale run / LoRA evals called "lstm_telemanom", PREREG_DEVIATIONS item 9):
  residual |yhat - y| vs a STATIC threshold max(median + 4*MAD, p99) of held-out TRAIN residuals; merge_gap/min_len.
  This is Telemanom-STYLE (LSTM forecaster + nonparametric threshold) but NOT the Telemanom error-thresholding method.

lstm_telemanom (faithful Telemanom NDT, Hundman et al. KDD 2018 / khundman/telemanom errors.py; PREREG_DEVIATIONS item 16):
  1. prediction errors e_t = |yhat_t - y_t| on the event window (normalised units);
  2. EWMA smoothing e_s = ewm(e, span=smoothing_span).mean();
  3. pre-check (telemanom compare_to_epsilon): no anomalies unless (std(e_s) > 0.05*std(y) or max(e_s) > 0.05*(p95-p5 of y))
     and max(e_s) > 0.05;
  4. dynamic epsilon = mean(e_s) + z*std(e_s), z in [z_lo, z_hi) step 0.5 (telemanom 2.5..12), choosing the z that maximises
     (dmean/mean + dstd/std) / (|E_seq|^2 + |e_a|) subject to |E_seq| <= 5 and |e_a| < 0.5*len(e_s), where e_a = indices with
     e_s >= epsilon expanded by +-(error_buffer-1) samples and E_seq the contiguous groups of e_a with length > 1 (default
     epsilon = mean + z_hi*std when no z qualifies); run on e_s and on the inverted errors mean + (mean - e_s) as telemanom does;
  5. pruning (telemanom prune_anoms): sequence maxima sorted descending + max of the non-anomalous errors; trailing sequences
     whose percent decrease to the next value is < p (0.13) are reclassified nominal;
  6. remaining sequences, restricted to t > baseline_end and length >= min_len (2) samples, become intervals; keep the 3 with
     the largest smoothed error (evidence-table cap, same as robust_z).
  Documented differences to telemanom: 1-step-ahead forecaster (telemanom: l_p = 10-step), 64-step history (telemanom 250),
  one error window per event window (telemanom: sliding windows of batch_size*window_size values; our event windows are
  <= 5761 samples), smoothing_span / error_buffer chosen on DEV windows (item 16); evidence stats (z_local = residual / train
  residual MAD) are computed exactly as for lstm_static.

Interface matches detector.robust_z_detect: {channel: {z_local, z_level, ..., intervals}}.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


class LSTMForecaster(nn.Module):
    def __init__(self, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B, T, 1)
        o, _ = self.lstm(x)
        return self.head(o[:, -1, :]).squeeze(-1)


def _mad(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 1e-9
    m = np.median(x)
    v = float(1.4826 * np.median(np.abs(x - m)))
    return v if v > 1e-9 else 1e-9


def _flags_to_intervals(flag: np.ndarray, index: pd.DatetimeIndex, merge_gap: int, min_len: int):
    out = []
    n = len(flag)
    i = 0
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] - 1 <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(index[a], index[b]) for a, b in merged if b - a + 1 >= min_len]


class ChannelLSTM:
    def __init__(self, seq_len=64, hidden=64, layers=2, device="cuda"):
        self.seq_len = seq_len
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = LSTMForecaster(hidden=hidden, layers=layers).to(self.device)
        self.mean = 0.0
        self.std = 1.0
        self.thr = None  # residual threshold in raw residual units (after z-score of series)
        self.train_resid_mad = 1.0

    def _norm(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std if self.std > 1e-9 else 1.0)

    def fit(self, series: pd.Series, mask_ok: Optional[np.ndarray] = None,
            n_seq=4000, epochs=12, batch=512, lr=1e-3, seed=0):
        x = series.astype("float64").values
        fin = x[np.isfinite(x)]
        if len(fin) < self.seq_len + 50:
            return False
        self.mean = float(np.median(fin))
        self.std = float(_mad(fin) / 1.4826) if _mad(fin) > 1e-9 else float(np.std(fin) or 1.0)
        z = self._norm(x)
        ok = np.isfinite(z)
        if mask_ok is not None:
            ok = ok & mask_ok
        # valid end indices i where i>=seq_len and z[i] and window z[i-seq_len:i] all ok
        rng = np.random.default_rng(seed)
        ends = []
        run = 0
        for i in range(len(z)):
            if ok[i]:
                run += 1
            else:
                run = 0
            if run >= self.seq_len + 1:
                ends.append(i)
        if len(ends) < 32:
            return False
        if len(ends) > n_seq:
            ends = rng.choice(np.array(ends), size=n_seq, replace=False)
        else:
            ends = np.array(ends)
        seqs = np.stack([z[i - self.seq_len:i] for i in ends])
        ys = np.array([z[i] for i in ends])
        # hold out last 15% of sampled (by time order) for threshold
        order = np.argsort(ends)
        seqs, ys, ends = seqs[order], ys[order], ends[order]
        n_val = max(32, int(0.15 * len(ys)))
        tr_x, tr_y = seqs[:-n_val], ys[:-n_val]
        va_x, va_y = seqs[-n_val:], ys[-n_val:]
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        xt = torch.tensor(tr_x[:, :, None], dtype=torch.float32, device=self.device)
        yt = torch.tensor(tr_y, dtype=torch.float32, device=self.device)
        n = len(tr_y)
        for ep in range(epochs):
            perm = rng.permutation(n)
            for a in range(0, n, batch):
                idx = perm[a:a + batch]
                pred = self.model(xt[idx])
                loss = torch.mean((pred - yt[idx]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()
        with torch.no_grad():
            pred = self.model(torch.tensor(va_x[:, :, None], dtype=torch.float32, device=self.device)).cpu().numpy()
        resid = np.abs(pred - va_y)
        self.train_resid_mad = _mad(resid)
        med = float(np.median(resid))
        self.thr = med + 4.0 * self.train_resid_mad
        # also a percentile floor so thr is never below 99th of train resid
        p99 = float(np.quantile(resid, 0.99)) if len(resid) else self.thr
        self.thr = max(self.thr, p99)
        return True

    @torch.no_grad()
    def residuals(self, series: pd.Series) -> pd.Series:
        x = series.astype("float64").values
        z = self._norm(x)
        err = np.full(len(z), np.nan, dtype=float)
        T = self.seq_len
        # batched rolling windows
        valid = np.isfinite(z)
        starts = [i for i in range(T, len(z)) if valid[i] and valid[i - T:i].all()]
        if not starts:
            return pd.Series(err, index=series.index)
        self.model.eval()
        bs = 1024
        arr = np.stack([z[i - T:i] for i in starts])
        preds = []
        for a in range(0, len(arr), bs):
            t = torch.tensor(arr[a:a + bs, :, None], dtype=torch.float32, device=self.device)
            preds.append(self.model(t).cpu().numpy())
        preds = np.concatenate(preds)
        for i, p in zip(starts, preds):
            err[i] = abs(float(p) - float(z[i]))
        return pd.Series(err, index=series.index)

    def state_dict_blob(self) -> dict:
        return {
            "seq_len": self.seq_len, "mean": self.mean, "std": self.std, "thr": self.thr,
            "train_resid_mad": self.train_resid_mad,
            "state": {k: v.cpu() for k, v in self.model.state_dict().items()},
        }

    def load_blob(self, blob: dict):
        self.seq_len = int(blob["seq_len"])
        self.mean = float(blob["mean"])
        self.std = float(blob["std"])
        self.thr = float(blob["thr"]) if blob["thr"] is not None else None
        self.train_resid_mad = float(blob.get("train_resid_mad") or 1.0)
        self.model.load_state_dict(blob["state"])
        self.model.to(self.device)
        self.model.eval()


class LSTMBank:
    """mission -> channel -> ChannelLSTM."""

    def __init__(self, path: Optional[Path] = None, device="cuda"):
        self.models: Dict[str, Dict[str, ChannelLSTM]] = {}
        self.device = device
        self.path = Path(path) if path else ROOT / "models" / "lstm_telemanom"
        if self.path.exists() and (self.path / "bank.pt").exists():
            self.load()

    def get(self, mission: str, channel: str) -> Optional[ChannelLSTM]:
        return self.models.get(mission, {}).get(channel)

    def add(self, mission: str, channel: str, m: ChannelLSTM):
        self.models.setdefault(mission, {})[channel] = m

    def save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        blob = {}
        meta = {}
        for miss, chs in self.models.items():
            blob[miss] = {}
            meta[miss] = {}
            for ch, m in chs.items():
                blob[miss][ch] = m.state_dict_blob()
                meta[miss][ch] = {"thr": m.thr, "mean": m.mean, "std": m.std, "seq_len": m.seq_len,
                                  "train_resid_mad": m.train_resid_mad}
        torch.save(blob, self.path / "bank.pt")
        (self.path / "thresholds.json").write_text(json.dumps(meta, indent=1))

    def load(self):
        blob = torch.load(self.path / "bank.pt", map_location="cpu", weights_only=False)
        self.models = {}
        for miss, chs in blob.items():
            self.models[miss] = {}
            for ch, b in chs.items():
                m = ChannelLSTM(seq_len=int(b.get("seq_len", 64)), device=self.device)
                m.load_blob(b)
                self.models[miss][ch] = m


BANK_V2 = ROOT / "models" / "lstm_telemanom_v2"   # v1 bank (unchanged weights) + channels it lacked, TRAIN only (item 16)

# Frozen Telemanom NDT parameters: smoothing_span/error_buffer chosen on the 223 DEV windows by max pooled micro interval F1
# (runs/20261118_202531_ndt_tune/NDT_TUNE.md, PREREG_DEVIATIONS item 16); p, z grid, max_seq, max_anom_frac = telemanom defaults.
NDT_DEFAULTS = {"smoothing_span": 5, "error_buffer": 100, "p": 0.13, "z_lo": 2.5, "z_hi": 12.0, "z_step": 0.5,
                "max_seq": 5, "max_anom_frac": 0.5, "min_len": 2}


def _consecutive_groups(idx: np.ndarray):
    if len(idx) == 0:
        return []
    br = np.where(np.diff(idx) != 1)[0]
    starts = np.concatenate([[0], br + 1])
    ends = np.concatenate([br, [len(idx) - 1]])
    return [(int(idx[a]), int(idx[b])) for a, b in zip(starts, ends)]


def _buffered(i_anom: np.ndarray, n: int, error_buffer: int) -> np.ndarray:
    if len(i_anom) == 0:
        return i_anom
    buf = np.arange(1, max(1, int(error_buffer)))
    parts = [i_anom]
    if len(buf):
        parts += [(i_anom[:, None] + buf[None, :]).ravel(), (i_anom[:, None] - buf[None, :]).ravel()]
    a = np.concatenate(parts)
    a = a[(a >= 0) & (a < n)]
    return np.unique(a)


def _find_epsilon(e_s: np.ndarray, prm: dict):
    """telemanom ErrorWindow.find_epsilon (returns epsilon)."""
    mean, sd = float(np.mean(e_s)), float(np.std(e_s))
    eps = mean + prm["z_hi"] * sd
    if sd <= 0 or mean <= 0:
        return eps
    best = -1e18
    n = len(e_s)
    for z in np.arange(prm["z_lo"], prm["z_hi"], prm["z_step"]):
        epsilon = mean + sd * z
        pruned = e_s[e_s < epsilon]
        i_anom = _buffered(np.argwhere(e_s >= epsilon).reshape(-1), n, prm["error_buffer"])
        if len(i_anom) == 0 or len(pruned) == 0:
            continue
        E_seq = [g for g in _consecutive_groups(i_anom) if g[0] != g[1]]
        mean_dec = (mean - float(np.mean(pruned))) / mean
        sd_dec = (sd - float(np.std(pruned))) / sd
        score = (mean_dec + sd_dec) / (len(E_seq) ** 2 + len(i_anom))
        if score >= best and len(E_seq) <= prm["max_seq"] and len(i_anom) < n * prm["max_anom_frac"]:
            best = score
            eps = epsilon
    return eps


def _anoms_for(e_s: np.ndarray, epsilon: float, prm: dict):
    """telemanom compare_to_epsilon + prune_anoms on one error vector; returns list of (i0, i1, max_e)."""
    n = len(e_s)
    i_anom = np.argwhere(e_s >= epsilon).reshape(-1)
    if len(i_anom) == 0:
        return []
    i_anom = _buffered(i_anom, n, prm["error_buffer"])
    E_seq = [g for g in _consecutive_groups(i_anom) if g[0] != g[1]]
    if not E_seq:
        return []
    nominal = np.ones(n, dtype=bool)
    nominal[i_anom] = False
    non_anom_max = float(np.max(e_s[nominal])) if nominal.any() else 0.0
    seq_max = np.array([float(np.max(e_s[a:b + 1])) for a, b in E_seq])
    srt = np.sort(seq_max)[::-1]
    srt = np.append(srt, [non_anom_max])
    remove = set()
    for i in range(len(srt) - 1):
        if srt[i] > 0 and (srt[i] - srt[i + 1]) / srt[i] < prm["p"]:
            remove |= set(np.argwhere(seq_max == srt[i]).reshape(-1).tolist())
        else:
            remove = set()
    return [(a, b, float(m)) for k, ((a, b), m) in enumerate(zip(E_seq, seq_max)) if k not in remove]


def telemanom_ndt(err: np.ndarray, y_norm: np.ndarray, params: Optional[dict] = None):
    """Telemanom nonparametric dynamic thresholding on one window.

    err: raw prediction errors (nan where no prediction); y_norm: normalised values (same length).
    Returns (e_s_full, sequences) where e_s_full is the smoothed error aligned to err (nan where no prediction) and
    sequences = [(i0, i1, max_e_s)] in positions of the FULL array (inclusive)."""
    prm = dict(NDT_DEFAULTS, **(params or {}))
    valid = np.where(np.isfinite(err))[0]
    e_full = np.full(len(err), np.nan)
    if len(valid) < 10:
        return e_full, []
    e = err[valid]
    e_s = pd.Series(e).ewm(span=float(prm["smoothing_span"])).mean().values
    e_full[valid] = e_s
    yv = y_norm[valid]
    yv = yv[np.isfinite(yv)]
    if len(yv) == 0:
        return e_full, []
    sd_values = float(np.std(yv))
    inter_range = float(np.percentile(yv, 95) - np.percentile(yv, 5))
    if not (float(np.std(e_s)) > 0.05 * sd_values or float(np.max(e_s)) > 0.05 * inter_range) or not float(np.max(e_s)) > 0.05:
        return e_full, []
    seqs = []
    eps = _find_epsilon(e_s, prm)
    seqs += _anoms_for(e_s, eps, prm)
    mean = float(np.mean(e_s))
    e_inv = np.array([mean + (mean - v) for v in e_s])
    eps_inv = _find_epsilon(e_inv, prm)
    seqs += _anoms_for(e_inv, eps_inv, prm)
    # union of normal + inverse sequences (telemanom concatenates i_anom of both), mapped back to full positions
    if not seqs:
        return e_full, []
    mark = np.zeros(len(e_s), dtype=bool)
    for a, b, _ in seqs:
        mark[a:b + 1] = True
    out = []
    for a, b in _consecutive_groups(np.where(mark)[0]):
        out.append((int(valid[a]), int(valid[b]), float(np.max(e_s[a:b + 1]))))
    return e_full, out


def lstm_telemanom_detect(df: pd.DataFrame, baseline_end: pd.Timestamp, bank: LSTMBank, mission: str,
                          params: Optional[dict] = None, max_intervals_per_channel: int = 3,
                          resid_cache: Optional[dict] = None) -> Dict[str, dict]:
    """Faithful Telemanom NDT on frozen per-channel LSTM residuals (see module docstring). Channels without a model are
    skipped. resid_cache (optional dict) memoises residuals per (id(df), channel) for parameter sweeps."""
    from detector import traces
    prm = dict(NDT_DEFAULTS, **(params or {}))
    res = {}
    for ch in df.columns:
        m = bank.get(mission, ch)
        if m is None or m.thr is None:
            continue
        s = df[ch]
        if s.notna().sum() < 10 or s.loc[:baseline_end].notna().sum() < 5:
            continue
        key = (id(df), ch)
        if resid_cache is not None and key in resid_cache:
            err = resid_cache[key]
        else:
            err = m.residuals(s)
            if resid_cache is not None:
                resid_cache[key] = err
        y_norm = m._norm(s.astype("float64").values)
        e_s, seqs = telemanom_ndt(err.values, y_norm, prm)
        after = np.asarray(err.index > baseline_end)
        ivs = []
        for a, b, _ in seqs:
            pos = np.arange(a, b + 1)
            pos = pos[after[pos]]
            if len(pos) < int(prm["min_len"]):
                continue
            ivs.append((err.index[pos[0]], err.index[pos[-1]], float(np.nanmax(e_s[pos]))))
        if not ivs:
            continue
        if len(ivs) > max_intervals_per_channel:
            ivs = sorted(ivs, key=lambda t: -t[2])[:max_intervals_per_channel]
        ivs = sorted((a, b) for a, b, _ in ivs)
        tr = traces(s, baseline_end)
        scale = m.train_resid_mad if m.train_resid_mad > 1e-9 else 1.0
        res[ch] = {**tr, "z_local": err / scale, "scale_local": scale, "intervals": ivs,
                   "detector": "lstm_telemanom", "ndt_params": prm}
    return res


def lstm_detect(df: pd.DataFrame, baseline_end: pd.Timestamp, bank: LSTMBank, mission: str,
                merge_gap: int = 10, min_len: int = 2, max_intervals_per_channel: int = 3) -> Dict[str, dict]:
    """lstm_static: score a window with frozen per-channel LSTMs and the static train-residual threshold (the detector
    called "lstm_telemanom" in the dev scale run / LoRA evals before item 16). Channels without a model are skipped."""
    from detector import traces
    res = {}
    for ch in df.columns:
        m = bank.get(mission, ch)
        if m is None or m.thr is None:
            continue
        s = df[ch]
        if s.notna().sum() < 10 or s.loc[:baseline_end].notna().sum() < 5:
            continue
        err = m.residuals(s)
        tr = traces(s, baseline_end)
        # use residual / train_resid_mad as z_local analogue
        scale = m.train_resid_mad if m.train_resid_mad > 1e-9 else 1.0
        z_err = err / scale
        flag = (err.values > m.thr) & np.isfinite(err.values) & np.asarray(err.index > baseline_end)
        ivs = _flags_to_intervals(flag, err.index, merge_gap, min_len)
        if len(ivs) > max_intervals_per_channel:
            def strength(ab):
                a, b = ab
                return -float(np.nanmax(err.loc[a:b].values))
            ivs = sorted(sorted(ivs, key=strength)[:max_intervals_per_channel])
        if ivs:
            res[ch] = {
                **tr,
                "z_local": z_err,  # residual in train-MAD units
                "scale_local": scale,
                "intervals": ivs,
                "detector": "lstm_telemanom",
                "thr": m.thr,
            }
    return res
