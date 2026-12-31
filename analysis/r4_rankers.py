"""Round 4 (major 1): gold-free script confidence scores, fitted and selected on the DEVELOPMENT split only.
The test split is read only to write the final scores (no fitting, no selection on test).
Rankers (one per script arm: plain, filt_k4, filt_sign; detectors pooled with detector indicators unless stated):
  lr    logistic regression on row features predicting strict_ok of the claim (C chosen by grouped 5-fold CV on dev)
  gbm   gradient-boosted trees (sklearn HistGradientBoosting; depth/iterations chosen by grouped 5-fold CV on dev)
  sign  sign-consistency / mixedness score: 2*(1-mixed) + sign_agree + shift_ratio (fixed formula, no fitting)
  heur  best single-feature heuristic per detector, chosen on dev among +/- each feature and 'sign'
  absz  |peak z| (the round-3 ranker, for reference)
Features (table fields only): log|peak z|, log|mean shift z|, |mean shift|/|peak| (shift_ratio), sign agreement of mean
shift and peak, mixed flag, log duration, log n_samples, log onset lag, onset rank, |peak z| rank, channel rank (by onset),
rows on the same channel, rows per event, distinct channels per event, synthetic flag, detector. The tables carry no
separate detector score; |peak z| is the detector's own strength statistic.
Observation claims are scored from their row. A temporal relation gets its weaker row's score minus 1e-4, so it falls just
after that row (the round-3 convention). Scores are mapped to the dev CDF of the arm's observation scores (values in [0, 1],
rounded to 1/400) so that the matched-yield code thresholds at most ~400 levels.
Dev selection criterion: micro strict precision of the top-m claims per event, averaged over m = 1, 2, 3 (and detectors).
usage: python r4_rankers.py R4_DIR OUT_DIR"""
import json, math, sys, warnings
warnings.filterwarnings("ignore")
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D, OUT = sys.argv[1:3]
import os; os.makedirs(OUT, exist_ok=True)
DETS = ["oracle", "robust_z", "lstm_telemanom"]
FEATS = ["l_peak", "l_shift", "shift_ratio", "sign_agree", "mixed", "l_dur", "l_ns", "l_onset", "onset_rank", "rank_abs_peak",
         "channel_rank", "rows_same_channel", "n_rows", "n_channels", "synthetic", "d_oracle", "d_robust_z", "d_telemanom"]
def fvec(rf, det, ds):
    return [math.log1p(rf["abs_peak_z"]), math.log1p(rf["abs_mean_shift_z"]), min(rf["shift_ratio"], 5.0), rf["sign_agree"], rf["mixed"],
            math.log1p(rf["duration_s"]), math.log1p(rf["n_samples"]), math.log1p(max(rf["onset_lag_s"], 0.0)), rf["onset_rank"],
            rf["rank_abs_peak"], rf["channel_rank"], rf["rows_same_channel"], rf["n_rows"], rf["n_channels"],
            0.0 if ds == "esa_adb" else 1.0, float(det == "oracle"), float(det == "robust_z"), float(det == "lstm_telemanom")]
def load(split, arm):
    return [json.loads(l) for l in open(f"{D}/feat_{split}_{arm}.jsonl")]
def sign_score(rf):
    return 2 * (1 - rf["mixed"]) + rf["sign_agree"] + min(rf["shift_ratio"], 1.0)
SIMPLE = {f: (lambda rf, f=f: rf[f]) for f in ["abs_peak_z", "abs_mean_shift_z", "shift_ratio", "sign_agree", "duration_s", "n_samples",
                                              "onset_lag_s", "onset_rank", "channel_rank", "rows_same_channel"]}
def topm_prec(claims, score, ms=(1, 2, 3), key="strict_ok"):
    """micro precision of the top-m claims per event (ties by |peak z|), averaged over m"""
    by = defaultdict(list)
    for c, s in zip(claims, score):
        by[(c["detector"], c["event_id"])].append((s, c.get("absz") or 0.0, c[key]))
    out = []
    for m in ms:
        k = ok = 0
        for v in by.values():
            v = sorted(v, key=lambda t: (-t[0], -t[1]))[:m]; k += len(v); ok += sum(t[2] for t in v)
        out.append(ok / k)
    return float(np.mean(out))
def claim_scores(claims, rowscore):
    """observation: its row's score; temporal relation: weaker row's score - 1e-4"""
    s = []
    for c in claims:
        rs = [rowscore(rf, c["detector"], c.get("dataset")) for rf in c["row_feats"]]
        if not rs: s.append(-1e9)
        elif c["type"] == "observation": s.append(rs[0])
        else: s.append(min(rs) - 1e-4)
    return np.array(s)
report = {"criterion": "dev micro strict precision of top-m claims per event, mean over m=1,2,3", "arms": {}}
for arm in ["plain", "filt_k4", "filt_sign"]:
    dev, test = load("dev", arm), load("test", arm)
    obs = [c for c in dev if c["type"] == "observation" and c["row_feats"]]
    X = np.array([fvec(c["row_feats"][0], c["detector"], c.get("dataset")) for c in obs]); y = np.array([c["strict_ok"] for c in obs], int)
    g = np.array([c["event_id"] for c in obs])
    gkf = GroupKFold(n_splits=5)
    def cv_crit(make):
        """out-of-fold dev predictions -> criterion on all dev claims (TR from their rows' OOF scores)"""
        oof = np.zeros(len(obs))
        for tr, te in gkf.split(X, y, g):
            m = make().fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        lut = {(c["detector"], c["event_id"], c["ids"][0]): p for c, p in zip(obs, oof)}
        sc = []
        for c in dev:
            if c["type"] == "observation" and c["row_feats"]: sc.append(lut[(c["detector"], c["event_id"], c["ids"][0])])
            else:
                rs = [lut.get((c["detector"], c["event_id"], i)) for i in c["ids"]]; rs = [r for r in rs if r is not None]
                sc.append(min(rs) - 1e-4 if rs else -1e9)
        return topm_prec(dev, sc), oof
    A = {"n_dev_obs": int(len(obs)), "dev_pass_rate": float(y.mean())}
    cands = {}
    for C in (0.01, 0.1, 1.0, 10.0):
        cands[("lr", C)] = cv_crit(lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)))[0]
    for depth in (2, 3):
        for it in (50, 150):
            cands[("gbm", depth, it)] = cv_crit(lambda depth=depth, it=it: HistGradientBoostingClassifier(max_depth=depth, max_iter=it, learning_rate=0.05, random_state=0))[0]
    best_lr = max([k for k in cands if k[0] == "lr"], key=lambda k: cands[k]); best_gbm = max([k for k in cands if k[0] == "gbm"], key=lambda k: cands[k])
    A["cv"] = {str(k): v for k, v in cands.items()}; A["lr_choice"] = str(best_lr); A["gbm_choice"] = str(best_gbm)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=best_lr[1], max_iter=2000)).fit(X, y)
    gbm = HistGradientBoostingClassifier(max_depth=best_gbm[1], max_iter=best_gbm[2], learning_rate=0.05, random_state=0).fit(X, y)
    A["lr_coef"] = dict(zip(FEATS, map(float, lr[-1].coef_[0])))
    def batched(model):
        memo = {}
        def prime(claims):
            keys = [tuple(fvec(rf, c["detector"], c.get("dataset"))) for c in claims for rf in c["row_feats"]]
            new = [k for k in set(keys) if k not in memo]
            if new:
                for k, v in zip(new, model.predict_proba(np.array(new))[:, 1]): memo[k] = float(v)
        def fn(rf, det, ds):
            return memo[tuple(fvec(rf, det, ds))]
        fn.prime = prime
        return fn
    rankers = {
        "lr": batched(lr),
        "gbm": batched(gbm),
        "sign": lambda rf, det, ds: sign_score(rf),
        "absz": lambda rf, det, ds: rf["abs_peak_z"],
    }
    # heuristic: per detector, best of +/- simple features and the sign score on dev (in-sample: no fitting beyond the choice)
    heur = {}; A["heur_dev"] = {}
    for det in DETS:
        dd = [c for c in dev if c["detector"] == det]; best = None
        for name, fn in list(SIMPLE.items()) + [("sign", sign_score)]:
            for sgn in (1, -1):
                v = topm_prec(dd, claim_scores(dd, lambda rf, d_, ds_, fn=fn, sgn=sgn: sgn * fn(rf)))
                if best is None or v > best[0]: best = (v, name, sgn)
        heur[det] = best; A["heur_dev"][det] = {"feature": best[1], "sign": best[2], "dev_crit": best[0]}
    rankers["heur"] = lambda rf, det, ds: heur[det][2] * (dict(SIMPLE, sign=sign_score)[heur[det][1]](rf))
    # dev criterion of every ranker (lr/gbm: grouped-CV out-of-fold; others: in-sample, no fitting), per detector too
    A["dev_crit"] = {"lr_cv": cands[best_lr], "gbm_cv": cands[best_gbm]}
    for name in ("sign", "absz", "heur"):
        A["dev_crit"][name] = topm_prec(dev, claim_scores(dev, rankers[name]))
    # dev CDF transform and test scores
    for name, fn in rankers.items():
        if hasattr(fn, "prime"): fn.prime(dev); fn.prime(test)
        dv = np.sort(np.array([fn(c["row_feats"][0], c["detector"], c.get("dataset")) for c in obs]))
        def tf(x, dv=dv):
            return np.round(np.searchsorted(dv, x, side="right") / len(dv) * 400) / 400
        sc = claim_scores(test, fn)
        with open(f"{OUT}/claims_{name}_{arm}.jsonl", "w") as f:
            for c, s in zip(test, sc):
                d = {k: v for k, v in c.items() if k != "row_feats"}
                d["raw_score"] = float(s); d["agreement"] = float(max(tf(s + 1e-4) - 1e-4, 0.0) if c["type"] != "observation" else tf(s))
                d["arm"] = f"{name}_{arm}"; f.write(json.dumps(d) + "\n")
    report["arms"][arm] = A
    print(arm, "lr", A["lr_choice"], "gbm", A["gbm_choice"], {k: round(v, 3) for k, v in A["dev_crit"].items()}, {d: (h["feature"], h["sign"], round(h["dev_crit"], 3)) for d, h in A["heur_dev"].items()})
json.dump(report, open(f"{OUT}/ranker_dev_report.json", "w"), indent=1)
