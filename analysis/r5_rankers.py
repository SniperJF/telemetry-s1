"""Round 5 (symmetric rankers): learned rankers for the 7B LoRA's own claims, fitted and selected on the DEVELOPMENT split only,
with the same protocol as the script rankers (r4_rankers.py): grouped (by event) 5-fold out-of-fold criterion, same grid
(LR C in {0.01, 0.1, 1, 10}; HistGradientBoosting depth {2, 3} x iterations {50, 150}, lr 0.05), label = strict_ok.
Features: agreement count out of the n samples (agreement x n), temporal-relation flag, number of cited ids, has-row flag,
log(1 + |claimed z|), and the same gold-free row features the script rankers use (r4_rankers.fvec) of the claim's cited row
(observation: its row; temporal relation: the weaker cited row by |peak z|; zeros if the claim cites no table row).
Dev criterion: micro strict precision of the top-m claims per (detector, event, seed), mean over m = 1, 2, 3 (ties by |claimed z|);
'agreement' (no fitting) is scored the same way. Test claims are only scored; scores are mapped to the dev CDF (1/400 grid).
usage: python r5_rankers.py R5_DIR OUT_DIR"""
import json, math, sys, os, warnings
warnings.filterwarnings("ignore")
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
def fvec_row(rf, det, ds):
    return [math.log1p(rf["abs_peak_z"]), math.log1p(rf["abs_mean_shift_z"]), min(rf["shift_ratio"], 5.0), rf["sign_agree"], rf["mixed"],
            math.log1p(rf["duration_s"]), math.log1p(rf["n_samples"]), math.log1p(max(rf["onset_lag_s"], 0.0)), rf["onset_rank"],
            rf["rank_abs_peak"], rf["channel_rank"], rf["rows_same_channel"], rf["n_rows"], rf["n_channels"],
            0.0 if ds == "esa_adb" else 1.0, float(det == "oracle"), float(det == "robust_z"), float(det == "lstm_telemanom")]
ROWF = ["l_peak", "l_shift", "shift_ratio", "sign_agree", "mixed", "l_dur", "l_ns", "l_onset", "onset_rank", "rank_abs_peak",
        "channel_rank", "rows_same_channel", "n_rows", "n_channels", "synthetic", "d_oracle", "d_robust_z", "d_telemanom"]
FEATS = ["agree_count", "is_tr", "n_ids", "has_row", "l_claim_z"] + ROWF
def fvec(c):
    rfs = c["row_feats"]; tr = c["type"] != "observation"
    rf = (min(rfs, key=lambda r: r["abs_peak_z"]) if tr else rfs[0]) if rfs else None
    rv = fvec_row(rf, c["detector"], c.get("dataset")) if rf else [0.0] * 14 + [0.0 if c.get("dataset") == "esa_adb" else 1.0,
         float(c["detector"] == "oracle"), float(c["detector"] == "robust_z"), float(c["detector"] == "lstm_telemanom")]
    return [c["agreement"] * c["n_samples"], float(tr), float(c["n_ids"]), float(rf is not None), math.log1p(c.get("claim_absz") or 0.0)] + rv
def topm_prec(claims, score, ms=(1, 2, 3), key="strict_ok"):
    by = defaultdict(list)
    for c, s in zip(claims, score):
        by[(c["detector"], c["event_id"], c["seed"])].append((s, c.get("claim_absz") or 0.0, c[key]))
    out = []
    for m in ms:
        k = ok = 0
        for v in by.values():
            v = sorted(v, key=lambda t: (-t[0], -t[1]))[:m]; k += len(v); ok += sum(t[2] for t in v)
        out.append(ok / k)
    return float(np.mean(out))
dev = [json.loads(l) for l in open(f"{D}/feat_dev_lora7.jsonl")]
DETMAP = {"lstm_static": "lstm_telemanom"}  # dev run (Nov 23 devcheck) labels the static-threshold LSTM detector 'lstm_static'
for c in dev: c["detector_orig"] = c["detector"]; c["detector"] = DETMAP.get(c["detector"], c["detector"])
test = [json.loads(l) for l in open(f"{D}/feat_test_lora7.jsonl")]
X = np.array([fvec(c) for c in dev]); y = np.array([c["strict_ok"] for c in dev], int); g = np.array([c["event_id"] for c in dev])
gkf = GroupKFold(n_splits=5)
def cv_crit(make):
    oof = np.zeros(len(dev))
    for tr, te in gkf.split(X, y, g):
        m = make().fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    return topm_prec(dev, oof), oof
rep = {"dev_detectors": dict(__import__("collections").Counter(c["detector_orig"] for c in dev)), "n_dev_claims": len(dev), "n_dev_events": int(len(set(g))), "dev_pass_rate": float(y.mean()), "features": FEATS, "cv": {}}
cands = {}
for C in (0.01, 0.1, 1.0, 10.0):
    cands[("lr", C)] = cv_crit(lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)))[0]
for depth in (2, 3):
    for it in (50, 150):
        cands[("gbm", depth, it)] = cv_crit(lambda depth=depth, it=it: HistGradientBoostingClassifier(max_depth=depth, max_iter=it, learning_rate=0.05, random_state=0))[0]
best_lr = max([k for k in cands if k[0] == "lr"], key=lambda k: cands[k]); best_gbm = max([k for k in cands if k[0] == "gbm"], key=lambda k: cands[k])
rep["cv"] = {str(k): v for k, v in cands.items()}; rep["lr_choice"] = str(best_lr); rep["gbm_choice"] = str(best_gbm)
agr = topm_prec(dev, [c["agreement"] for c in dev])
rep["dev_crit"] = {"agreement": agr, "lr_cv": cands[best_lr], "gbm_cv": cands[best_gbm]}
rep["dev_crit_by_detector"] = {}
lr = make_pipeline(StandardScaler(), LogisticRegression(C=best_lr[1], max_iter=3000)).fit(X, y)
gbm = HistGradientBoostingClassifier(max_depth=best_gbm[1], max_iter=best_gbm[2], learning_rate=0.05, random_state=0).fit(X, y)
rep["lr_coef"] = dict(zip(FEATS, map(float, lr[-1].coef_[0])))
Xt = np.array([fvec(c) for c in test])
for name, model in (("lr", lr), ("gbm", gbm)):
    dv = np.sort(model.predict_proba(X)[:, 1]); st = model.predict_proba(Xt)[:, 1]
    with open(f"{OUT}/claims_lora_{name}.jsonl", "w") as f:
        for c, s in zip(test, st):
            d = {k: v for k, v in c.items() if k != "row_feats"}
            d["raw_score"] = float(s); d["agreement_orig"] = c["agreement"]
            d["agreement"] = float(np.round(np.searchsorted(dv, s, side="right") / len(dv) * 400) / 400)
            d["arm"] = f"lora_{name}"; f.write(json.dumps(d) + "\n")
for det in ("oracle", "robust_z", "lstm_telemanom"):
    ix = [i for i, c in enumerate(dev) if c["detector"] == det]; dd = [dev[i] for i in ix]
    rep["dev_crit_by_detector"][det] = {"agreement": topm_prec(dd, [c["agreement"] for c in dd]),
        "lr_insample_refit": topm_prec(dd, lr.predict_proba(X[ix])[:, 1]), "gbm_insample_refit": topm_prec(dd, gbm.predict_proba(X[ix])[:, 1])}
best = max(rep["dev_crit"], key=lambda k: rep["dev_crit"][k]); rep["best_lora_ranker"] = best
json.dump(rep, open(f"{OUT}/lora_ranker_dev_report.json", "w"), indent=1)
print(json.dumps({k: rep[k] for k in ("n_dev_claims", "n_dev_events", "dev_pass_rate", "lr_choice", "gbm_choice", "dev_crit", "best_lora_ranker")}))
print({k: round(v, 3) for k, v in rep["cv"].items()})
