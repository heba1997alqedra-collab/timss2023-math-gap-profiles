"""
Stage 4-5: Predict knowledge-gap profile membership from contextual variables
(XGBoost + multi-class focal loss), explain with SHAP, validate on Palestine.

Design (Chapter 4):
  * train/test split at the school level (80/20), stratified by class
  * Bayesian hyper-parameter optimisation (Optuna, TPE) with 5-fold grouped CV
    on the training schools, maximising macro-F1
  * focal loss (gamma = 2) with per-class alpha from inverse class frequency
  * missing values handled natively by XGBoost
  * the trained model is applied unchanged to Palestine

Usage: python 05_predict_explain.py [feature_set]   feature_set in {S, SC, SCT}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (f1_score, precision_recall_fscore_support, accuracy_score,
                             confusion_matrix, cohen_kappa_score, balanced_accuracy_score)

WD = Path(os.environ.get("THESIS_DIR", "."))
FEATSET = sys.argv[1] if len(sys.argv) > 1 else "SCT"
N_TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
LABELS = sys.argv[3] if len(sys.argv) > 3 else "soft"   # soft = posterior-weighted training
import os
CLASS_TAG = os.environ.get("CLASS_TAG", "")          # e.g. "_K3": use data/classes_dev_K3.csv
MINPOST = float(os.environ.get("MINPOST", "0"))      # keep only students whose modal posterior >= MINPOST
OUT = WD / "results" / f"stage4_{FEATSET}_{LABELS}{CLASS_TAG}{('_minpost%02d' % round(100 * MINPOST)) if MINPOST > 0 else ''}"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
GAMMA = 2.0
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------- data
ctx_dev = pd.read_csv(WD / "data/context_dev.csv")
ctx_pse = pd.read_csv(WD / "data/context_pse.csv")
cls_dev = pd.read_csv(WD / f"data/classes_dev{CLASS_TAG}.csv")
cls_pse = pd.read_csv(WD / f"data/classes_pse{CLASS_TAG}.csv")
if MINPOST > 0:                                       # confidently classified students only
    kd = cls_dev.filter(like="post_").max(axis=1).to_numpy() >= MINPOST
    kp = cls_pse.filter(like="post_").max(axis=1).to_numpy() >= MINPOST
    ctx_dev, cls_dev = ctx_dev[kd].reset_index(drop=True), cls_dev[kd].reset_index(drop=True)
    ctx_pse, cls_pse = ctx_pse[kp].reset_index(drop=True), cls_pse[kp].reset_index(drop=True)
    print(f"MINPOST {MINPOST}: kept {kd.sum()} of {len(kd)} development and {kp.sum()} of {len(kp)} Palestine students")
assert (ctx_dev.IDSTUD.values == cls_dev.IDSTUD.values).all()
assert (ctx_pse.IDSTUD.values == cls_pse.IDSTUD.values).all()
labels = json.load(open(WD / "data/var_labels.json", encoding="utf-8")) if (WD / "data/var_labels.json").exists() else {}

prefixes = {"S": ("S_",), "SC": ("S_", "C_"), "SCT": ("S_", "C_", "T_")}[FEATSET]
feats = [c for c in ctx_dev.columns if c.startswith(prefixes)]
X = ctx_dev[feats].to_numpy(dtype=float)
Xp = ctx_pse[feats].to_numpy(dtype=float)
y = cls_dev["class"].to_numpy() - 1
yp = cls_pse["class"].to_numpy() - 1
K = int(y.max()) + 1
post_cols = [f"post_{k + 1}" for k in range(K)]
Pdev = cls_dev[post_cols].to_numpy(dtype=float)
Ppse = cls_pse[post_cols].to_numpy(dtype=float)
groups = (ctx_dev.IDCNTRY.astype(str) + "_" + ctx_dev.IDSCHOOL.astype(str)).to_numpy()
print(f"Feature set {FEATSET}: {len(feats)} predictors, N dev = {len(y)}, N PSE = {len(yp)}, K = {K}")


def pretty(v):
    return labels.get(v, v)


# ----------------------------------------------------------------------------- focal loss
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def focal_grad_hess(z, yy, alpha, gamma=GAMMA):
    """Multi-class focal loss L = -alpha_y (1 - p_y)^gamma log p_y on softmax(z).
    Returns gradient and diagonal Hessian w.r.t. the raw scores z (n x K)."""
    p = softmax(z)
    n = len(yy)
    pt = np.clip(p[np.arange(n), yy], 1e-12, 1 - 1e-12)
    a = alpha[yy]
    onem = 1 - pt
    logp = np.log(pt)
    A = a * (gamma * onem ** (gamma - 1) * pt * logp - onem ** gamma)               # dL/dz_j = A (d_jy - p_j)
    dA = a * (-gamma * (gamma - 1) * onem ** (gamma - 2) * pt * logp
              + gamma * onem ** (gamma - 1) * (logp + 2))                           # dA/dpt
    Y = np.zeros_like(p)
    Y[np.arange(n), yy] = 1
    D = Y - p
    grad = A[:, None] * D
    hess = dA[:, None] * pt[:, None] * D ** 2 - A[:, None] * p * (1 - p)
    return grad, np.maximum(hess, 1e-6)


def check_derivatives():
    z = rng.normal(size=(5, 4)); yy = rng.integers(0, 4, 5); al = rng.uniform(0.5, 2, 4)

    def loss(zz):
        p = softmax(zz); pt = p[np.arange(5), yy]
        return -(al[yy] * (1 - pt) ** GAMMA * np.log(pt))
    g, _ = focal_grad_hess(z, yy, al)
    eps = 1e-6; gn = np.zeros_like(z); hn = np.zeros_like(z)
    for j in range(4):
        zp = z.copy(); zp[:, j] += eps; zm = z.copy(); zm[:, j] -= eps
        gn[:, j] = (loss(zp) - loss(zm)) / (2 * eps)
        hn[:, j] = (loss(zp) - 2 * loss(z) + loss(zm)) / eps ** 2
    p = softmax(z); pt = p[np.arange(5), yy]; onem = 1 - pt; logp = np.log(pt); a = al[yy]
    A = a * (GAMMA * onem ** (GAMMA - 1) * pt * logp - onem ** GAMMA)
    dA = a * (-GAMMA * (GAMMA - 1) * onem ** (GAMMA - 2) * pt * logp + GAMMA * onem ** (GAMMA - 1) * (logp + 2))
    Y = np.eye(4)[yy]; D = Y - p
    h_exact = dA[:, None] * pt[:, None] * D ** 2 - A[:, None] * p * (1 - p)
    assert np.allclose(g, gn, atol=1e-5), "focal gradient check failed"
    assert np.allclose(h_exact, hn, atol=1e-3), "focal hessian check failed"
    print("Focal-loss gradient/Hessian check passed")


check_derivatives()


def make_obj(alpha):
    def obj(preds, dtrain):
        yy = dtrain.get_label().astype(int)
        z = preds.reshape(len(yy), K)
        g, h = focal_grad_hess(z, yy, alpha)
        w = dtrain.get_weight()
        if w is not None and len(w) == len(yy):
            g, h = g * w[:, None], h * w[:, None]
        return g, h
    return obj


def macro_f1_metric(preds, dmat):
    yy = dmat.get_label().astype(int)
    pr = preds.reshape(len(yy), K).argmax(1)
    return "macroF1", f1_score(yy, pr, average="macro")


def class_alpha(yy, power, W=None):
    freq = W.mean(0) if (LABELS == "soft" and W is not None) else np.bincount(yy, minlength=K) / len(yy)
    a = (1 / freq) ** power
    return a / a.mean()


def expand_soft(Xm, W):
    """Each student enters K times (once per class) weighted by the posterior probability,
    so classification uncertainty from the latent class model is carried into training."""
    n = len(Xm)
    return np.repeat(Xm, K, axis=0), np.tile(np.arange(K), n), W.reshape(-1)


def train_model(Xtr, ytr, params, n_rounds, alpha, Xva=None, yva=None, early=30, Wtr=None):
    if LABELS == "soft" and Wtr is not None:
        Xe, ye, we = expand_soft(Xtr, Wtr)
        dtr = xgb.DMatrix(Xe, label=ye, weight=we, missing=np.nan)
    else:
        dtr = xgb.DMatrix(Xtr, label=ytr, missing=np.nan)
    evals, kw = [], {}
    if Xva is not None:
        dva = xgb.DMatrix(Xva, label=yva, missing=np.nan)
        evals = [(dva, "val")]
        kw = dict(early_stopping_rounds=early, custom_metric=macro_f1_metric, maximize=True)
    p = dict(params, num_class=K, disable_default_eval_metric=1, tree_method="hist", seed=SEED, nthread=4)
    return xgb.train(p, dtr, num_boost_round=n_rounds, obj=make_obj(alpha), evals=evals, verbose_eval=False, **kw)


def predict_proba(bst, Xm):
    bi = bst.attr("best_iteration")
    rng_ = (0, int(bi) + 1) if bi is not None else (0, 0)
    z = bst.predict(xgb.DMatrix(Xm, missing=np.nan), output_margin=True, iteration_range=rng_)
    return softmax(z.reshape(len(Xm), K))


# ----------------------------------------------------------------------------- split (school level)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr_idx, te_idx = next(sgkf.split(X, y, groups))
assert not set(groups[tr_idx]) & set(groups[te_idx])
Xtr, ytr, gtr, Wtr = X[tr_idx], y[tr_idx], groups[tr_idx], Pdev[tr_idx]
Xte, yte, Wte = X[te_idx], y[te_idx], Pdev[te_idx]
print(f"Train N = {len(ytr)} ({len(set(gtr))} schools), Test N = {len(yte)} ({len(set(groups[te_idx]))} schools)")

# ----------------------------------------------------------------------------- Bayesian optimisation
inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1).split(Xtr, ytr, gtr))


def objective(trial):
    params = {
        "eta": trial.suggest_float("eta", 0.03, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "lambda": trial.suggest_float("lambda", 1e-2, 50, log=True),
        "alpha": trial.suggest_float("alpha", 1e-3, 10, log=True),
    }
    power = trial.suggest_float("alpha_power", 0.0, 1.0)
    scores, rounds = [], []
    for k, (a, b) in enumerate(inner):
        al = class_alpha(ytr[a], power, Wtr[a])
        bst = train_model(Xtr[a], ytr[a], params, 2000, al, Xtr[b], ytr[b], Wtr=Wtr[a])
        pr = predict_proba(bst, Xtr[b]).argmax(1)
        scores.append(f1_score(ytr[b], pr, average="macro"))
        rounds.append(bst.best_iteration + 1)
        trial.report(np.mean(scores), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    trial.set_user_attr("n_rounds", int(np.mean(rounds)))
    return float(np.mean(scores))


t0 = time.time()
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
optuna.logging.set_verbosity(optuna.logging.WARNING)


def log_trial(st, tr):
    done = [t.value for t in st.trials if t.value is not None and t.state.name == "COMPLETE"]
    with open(OUT / "optuna_progress.txt", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} trial {tr.number} {tr.state.name} "
                 f"value={tr.value} best={max(done) if done else None}\n")


study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False, callbacks=[log_trial])
best = study.best_trial
print(f"Optuna: best CV macro-F1 = {best.value:.4f} after {len(study.trials)} trials ({(time.time() - t0) / 60:.1f} min)")
study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)

bp = {k: v for k, v in best.params.items() if k != "alpha_power"}
alpha = class_alpha(ytr, best.params["alpha_power"], Wtr)
n_rounds = best.user_attrs["n_rounds"]
final = train_model(Xtr, ytr, bp, n_rounds, alpha, Wtr=Wtr)
final.save_model(str(OUT / "xgb_focal_model.json"))
json.dump({"params": bp, "alpha_power": best.params["alpha_power"], "alpha": alpha.tolist(),
           "n_rounds": n_rounds, "gamma": GAMMA, "labels": LABELS, "cv_macroF1": best.value, "features": feats,
           "xgboost": xgb.__version__, "shap": shap.__version__, "optuna": optuna.__version__},
          open(OUT / "model_config.json", "w"), indent=2)


# ----------------------------------------------------------------------------- evaluation
def soft_scores(W, P):
    pr = P.argmax(1)
    return {"expected_accuracy_vs_posterior": float(W[np.arange(len(pr)), pr].mean()),
            "chance_expected_accuracy": float((W * W.mean(0)).sum(1).mean()),
            "soft_cross_entropy": float(-(W * np.log(np.clip(P, 1e-12, 1))).sum(1).mean()),
            "baseline_cross_entropy_prior": float(-(W * np.log(W.mean(0))).sum(1).mean())}


def evaluate(yt, P, name, W=None):
    pr = P.argmax(1)
    prec, rec, f1, sup = precision_recall_fscore_support(yt, pr, labels=range(K), zero_division=0)
    per = pd.DataFrame({"class": np.arange(1, K + 1), "precision": prec, "recall": rec, "f1": f1, "support": sup})
    summ = {"sample": name, "N": len(yt), "accuracy": accuracy_score(yt, pr),
            "balanced_accuracy": balanced_accuracy_score(yt, pr),
            "macro_F1": f1_score(yt, pr, average="macro"), "weighted_F1": f1_score(yt, pr, average="weighted"),
            "cohen_kappa": cohen_kappa_score(yt, pr)}
    if W is not None:
        summ.update(soft_scores(W, P))
    cm = pd.DataFrame(confusion_matrix(yt, pr, labels=range(K)),
                      index=[f"true_{k + 1}" for k in range(K)], columns=[f"pred_{k + 1}" for k in range(K)])
    return per, summ, cm


P_te = predict_proba(final, Xte)
P_ps = predict_proba(final, Xp)
rows = []
for name, yt, P, W in [("Development test", yte, P_te, Wte), ("Palestine", yp, P_ps, Ppse)]:
    per, summ, cm = evaluate(yt, P, name, W)
    tag = name.split()[0].lower()
    per.round(4).to_csv(OUT / f"per_class_{tag}.csv", index=False)
    cm.to_csv(OUT / f"confusion_{tag}.csv")
    rows.append(summ)
    print(f"\n{name}:\n", per.round(3).to_string(index=False), "\n", cm.to_string())

# baselines on the same split: majority class, plain cross-entropy XGBoost (no focal, no alpha)
maj = np.bincount(ytr).argmax()
for name, yt in [("Development test", yte), ("Palestine", yp)]:
    pr = np.full(len(yt), maj)
    rows.append({"sample": name + " | baseline: majority class", "N": len(yt), "accuracy": accuracy_score(yt, pr),
                 "balanced_accuracy": balanced_accuracy_score(yt, pr), "macro_F1": f1_score(yt, pr, average="macro"),
                 "weighted_F1": f1_score(yt, pr, average="weighted"), "cohen_kappa": 0.0})
if LABELS == "soft":
    Xe, ye, we = expand_soft(Xtr, Wtr); dce = xgb.DMatrix(Xe, label=ye, weight=we, missing=np.nan)
else:
    dce = xgb.DMatrix(Xtr, label=ytr, missing=np.nan)
ce = xgb.train(dict(bp, num_class=K, objective="multi:softprob", tree_method="hist", seed=SEED, nthread=4),
               dce, num_boost_round=n_rounds)
for name, yt, Xm in [("Development test", yte, Xte), ("Palestine", yp, Xp)]:
    pr = ce.predict(xgb.DMatrix(Xm, missing=np.nan)).argmax(1)
    rows.append({"sample": name + " | baseline: XGBoost cross-entropy", "N": len(yt), "accuracy": accuracy_score(yt, pr),
                 "balanced_accuracy": balanced_accuracy_score(yt, pr), "macro_F1": f1_score(yt, pr, average="macro"),
                 "weighted_F1": f1_score(yt, pr, average="weighted"), "cohen_kappa": cohen_kappa_score(yt, pr)})
summary = pd.DataFrame(rows)
summary.round(4).to_csv(OUT / "performance_summary.csv", index=False)
print("\n", summary.round(3).to_string(index=False))

# ----------------------------------------------------------------------------- SHAP
explainer = shap.TreeExplainer(final)


def shap_values(Xm):
    sv = explainer.shap_values(Xm)                      # (n, p, K) or list of K arrays
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv
    return sv


sv_te = shap_values(Xte)
sv_ps = shap_values(Xp)
np.save(OUT / "shap_dev_test.npy", sv_te.astype(np.float32))
np.save(OUT / "shap_palestine.npy", sv_ps.astype(np.float32))

imp = pd.DataFrame({"variable": feats, "label": [pretty(f) for f in feats]})
for k in range(K):
    imp[f"class_{k + 1}"] = np.abs(sv_te[:, :, k]).mean(0)
imp["overall"] = imp[[f"class_{k + 1}" for k in range(K)]].mean(1)
imp["overall_PSE"] = np.abs(sv_ps).mean((0, 2))
imp["rank_dev"] = imp.overall.rank(ascending=False).astype(int)
imp["rank_PSE"] = imp.overall_PSE.rank(ascending=False).astype(int)
imp.sort_values("overall", ascending=False).to_csv(OUT / "shap_importance.csv", index=False)

top = imp.sort_values("overall", ascending=False).head(20)
rho = imp[["overall", "overall_PSE"]].corr(method="spearman").iloc[0, 1]
top20_overlap = len(set(top.variable) & set(imp.sort_values("overall_PSE", ascending=False).head(20).variable))
json.dump({"spearman_importance_dev_vs_PSE": rho, "top20_overlap": top20_overlap},
          open(OUT / "shap_transportability.json", "w"), indent=2)
print(f"\nSHAP importance, dev test vs Palestine: Spearman rho = {rho:.3f}; top-20 overlap = {top20_overlap}/20")

# global bar plot (stacked by class)
fig, ax = plt.subplots(figsize=(9, 7))
left = np.zeros(len(top))
for k in range(K):
    vals = top[f"class_{k + 1}"].values / K
    ax.barh(range(len(top)), vals, left=left, label=f"Class {k + 1}")
    left += vals
ax.set_yticks(range(len(top))); ax.set_yticklabels([t[:60] for t in top.label]); ax.invert_yaxis()
ax.set_xlabel("mean |SHAP value| (average over classes)"); ax.legend(fontsize=8)
ax.set_title("Top 20 contextual predictors of profile membership")
plt.tight_layout(); plt.savefig(OUT / "shap_global_top20.png", dpi=200); plt.close()

# beeswarm per class
for k in range(K):
    ex = shap.Explanation(values=sv_te[:, :, k], data=Xte, feature_names=[pretty(f)[:55] for f in feats])
    plt.figure()
    shap.plots.beeswarm(ex, max_display=15, show=False)
    plt.title(f"Class {k + 1}: SHAP values (development test set)")
    plt.tight_layout(); plt.savefig(OUT / f"shap_beeswarm_class{k + 1}.png", dpi=200, bbox_inches="tight"); plt.close()

# dependence plots for the 6 most important predictors (class with largest effect)
for v in top.variable.head(6):
    j = feats.index(v)
    k = int(np.argmax([np.abs(sv_te[:, j, c]).mean() for c in range(K)]))
    plt.figure(figsize=(5, 4))
    plt.scatter(Xte[:, j], sv_te[:, j, k], s=3, alpha=0.3)
    plt.axhline(0, color="grey", lw=0.8)
    plt.xlabel(pretty(v)[:60]); plt.ylabel(f"SHAP value for class {k + 1}")
    plt.tight_layout(); plt.savefig(OUT / f"shap_dependence_{v}.png", dpi=200); plt.close()

# local explanation: one correctly classified test student per class
pr_te = P_te.argmax(1)
for k in range(K):
    ids = np.where((yte == k) & (pr_te == k))[0]
    if len(ids) == 0:
        continue
    i = ids[np.argmax(P_te[ids, k])]
    ex = shap.Explanation(values=sv_te[i, :, k], base_values=explainer.expected_value[k],
                          data=Xte[i], feature_names=[pretty(f)[:55] for f in feats])
    plt.figure()
    shap.plots.waterfall(ex, max_display=12, show=False)
    plt.title(f"Example student predicted in class {k + 1}")
    plt.tight_layout(); plt.savefig(OUT / f"shap_local_example_class{k + 1}.png", dpi=200, bbox_inches="tight"); plt.close()

pd.DataFrame({"IDCNTRY": ctx_pse.IDCNTRY, "IDSTUD": ctx_pse.IDSTUD, "reference_class": yp + 1,
              "predicted_class": P_ps.argmax(1) + 1,
              **{f"prob_{k + 1}": P_ps[:, k].round(4) for k in range(K)}}).to_csv(OUT / "palestine_predictions.csv", index=False)
print(f"\nDone. Results in {OUT}")
