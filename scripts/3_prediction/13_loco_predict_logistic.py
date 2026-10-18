"""
Stage 4, robustness: (a) a simple multinomial logistic-regression baseline on the same
school-level split as the main model, and (b) leave-one-country-out (LOCO) prediction.

(a) Logistic baseline: median imputation + missing-value indicators, standardisation,
    L2-penalised multinomial logistic regression (penalty chosen by 5-fold grouped CV on
    the training schools), posterior-weighted training rows and inverse-frequency class
    weights (same target as the focal-loss model: macro-F1).
(b) LOCO: for each development country, the focal-loss XGBoost model (hyper-parameters
    fixed at the values selected in 05_predict_explain.py, feature set SC) and the logistic
    baseline are trained on the other four countries and evaluated on the left-out country
    and on Palestine. Hyper-parameters are not re-tuned within each fold (stated limitation).

Usage: python 13_loco_predict_logistic.py
"""
import json
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score

WD = Path(os.environ.get("THESIS_DIR", "."))
OUT = WD / "results" / "stage4_robustness"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
GAMMA = 2.0
cfg = json.load(open(WD / "results/stage4_SC_soft/model_config.json"))

ctx_dev = pd.read_csv(WD / "data/context_dev.csv")
ctx_pse = pd.read_csv(WD / "data/context_pse.csv")
cls_dev = pd.read_csv(WD / "data/classes_dev.csv")
cls_pse = pd.read_csv(WD / "data/classes_pse.csv")
assert (ctx_dev.IDSTUD.values == cls_dev.IDSTUD.values).all()
assert (ctx_pse.IDSTUD.values == cls_pse.IDSTUD.values).all()
feats = cfg["features"]
X = ctx_dev[feats].to_numpy(dtype=float)
Xp = ctx_pse[feats].to_numpy(dtype=float)
y = cls_dev["class"].to_numpy() - 1
yp = cls_pse["class"].to_numpy() - 1
K = int(y.max()) + 1
post_cols = [f"post_{k + 1}" for k in range(K)]
Pdev = cls_dev[post_cols].to_numpy(dtype=float)
Ppse = cls_pse[post_cols].to_numpy(dtype=float)
cnt = cls_dev["CNT"].to_numpy()
groups = (ctx_dev.IDCNTRY.astype(str) + "_" + ctx_dev.IDSCHOOL.astype(str)).to_numpy()
print(f"{len(feats)} predictors, N dev = {len(y)}, N PSE = {len(yp)}, K = {K}")


# ----------------------------------------------------------------------------- focal-loss XGBoost (as in 05)
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def focal_grad_hess(z, yy, alpha, gamma=GAMMA):
    p = softmax(z)
    n = len(yy)
    pt = np.clip(p[np.arange(n), yy], 1e-12, 1 - 1e-12)
    a = alpha[yy]
    onem = 1 - pt
    logp = np.log(pt)
    A = a * (gamma * onem ** (gamma - 1) * pt * logp - onem ** gamma)
    dA = a * (-gamma * (gamma - 1) * onem ** (gamma - 2) * pt * logp + gamma * onem ** (gamma - 1) * (logp + 2))
    Y = np.zeros_like(p)
    Y[np.arange(n), yy] = 1
    D = Y - p
    return A[:, None] * D, np.maximum(dA[:, None] * pt[:, None] * D ** 2 - A[:, None] * p * (1 - p), 1e-6)


def make_obj(alpha):
    def obj(preds, dtrain):
        yy = dtrain.get_label().astype(int)
        g, h = focal_grad_hess(preds.reshape(len(yy), K), yy, alpha)
        w = dtrain.get_weight()
        return g * w[:, None], h * w[:, None]
    return obj


def class_alpha(W, power):
    a = (1 / W.mean(0)) ** power
    return a / a.mean()


def fit_xgb(Xtr, Wtr):
    n = len(Xtr)
    dtr = xgb.DMatrix(np.repeat(Xtr, K, axis=0), label=np.tile(np.arange(K), n), weight=Wtr.reshape(-1), missing=np.nan)
    p = dict(cfg["params"], num_class=K, disable_default_eval_metric=1, tree_method="hist", seed=SEED, nthread=4)
    bst = xgb.train(p, dtr, num_boost_round=cfg["n_rounds"], obj=make_obj(class_alpha(Wtr, cfg["alpha_power"])))
    return lambda Xm: softmax(bst.predict(xgb.DMatrix(Xm, missing=np.nan), output_margin=True).reshape(len(Xm), K))


# ----------------------------------------------------------------------------- logistic baseline
def prep_logistic(Xtr):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0, med)
    miss_cols = np.isnan(Xtr).any(axis=0)

    def tf(Xm):
        Z = np.where(np.isnan(Xm), med, Xm)
        return np.hstack([Z, np.isnan(Xm[:, miss_cols]).astype(float)])
    Ztr = tf(Xtr)
    mu, sd = Ztr.mean(0), Ztr.std(0)
    sd[sd == 0] = 1
    return lambda Xm: (tf(Xm) - mu) / sd


def fit_logistic(Xtr, Wtr, C):
    tf = prep_logistic(Xtr)
    n = len(Xtr)
    cw = 1 / Wtr.mean(0)
    cw = cw / cw.mean()
    Z = np.repeat(tf(Xtr), K, axis=0)
    lab = np.tile(np.arange(K), n)
    w = Wtr.reshape(-1) * cw[lab]
    m = LogisticRegression(C=C, max_iter=2000, tol=1e-4)
    m.fit(Z, lab, sample_weight=w)
    return lambda Xm: m.predict_proba(tf(Xm))


def scores(yt, P, W, name, model, extra=None):
    pr = P.argmax(1)
    r = {"sample": name, "model": model, "N": len(yt), "accuracy": accuracy_score(yt, pr),
         "macro_F1": f1_score(yt, pr, average="macro"), "cohen_kappa": cohen_kappa_score(yt, pr),
         "expected_accuracy_vs_posterior": float(W[np.arange(len(pr)), pr].mean()),
         "chance_expected_accuracy": float((W * W.mean(0)).sum(1).mean())}
    if extra:
        r.update(extra)
    return r


t0 = time.time()
rows = []

# ---- (a) logistic baseline on the main school-level split (same split as 05) --------------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr_idx, te_idx = next(sgkf.split(X, y, groups))
inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1).split(X[tr_idx], y[tr_idx], groups[tr_idx]))
cv = {}
for C in [0.001, 0.003, 0.01, 0.03, 0.1]:
    s = []
    for a, b in inner:
        f = fit_logistic(X[tr_idx][a], Pdev[tr_idx][a], C)
        s.append(f1_score(y[tr_idx][b], f(X[tr_idx][b]).argmax(1), average="macro"))
    cv[C] = float(np.mean(s))
    print(f"logistic C={C}: CV macro-F1 = {cv[C]:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
C_best = max(cv, key=cv.get)
json.dump({"C_grid_cv_macroF1": {str(k): v for k, v in cv.items()}, "C_best": C_best}, open(OUT / "logistic_tuning.json", "w"), indent=2)
flog = fit_logistic(X[tr_idx], Pdev[tr_idx], C_best)
rows.append(scores(y[te_idx], flog(X[te_idx]), Pdev[te_idx], "Development test (main split)", "logistic"))
rows.append(scores(yp, flog(Xp), Ppse, "Palestine (main split)", "logistic"))

# ---- (b) leave-one-country-out ------------------------------------------------------------
for c in sorted(set(cnt)):
    tr, te = cnt != c, cnt == c
    fx = fit_xgb(X[tr], Pdev[tr])
    fl = fit_logistic(X[tr], Pdev[tr], C_best)
    for model, f in [("XGBoost focal", fx), ("logistic", fl)]:
        rows.append(scores(y[te], f(X[te]), Pdev[te], f"left-out country {c}", model, {"left_out": c}))
        rows.append(scores(yp, f(Xp), Ppse, f"Palestine (trained without {c})", model, {"left_out": c}))
    print(f"LOCO {c} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "loco_and_logistic_performance.csv", index=False)

res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "loco_and_logistic_performance.csv", index=False)
print(res.to_string(index=False))
print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {OUT}")
