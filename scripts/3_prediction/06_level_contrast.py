"""
Contrast analysis: can the SAME contextual variables predict the overall LEVEL
of mathematics performance (theta from the diagnostic model)?
If level is predictable but profile shape is not, the weak profile prediction
reflects the nature of the target, not a failure of the modelling pipeline.

Two targets, same predictors (student + school), same school-level split as Stage 4:
  (a) theta (continuous)            -> XGBoost regression, R^2
  (b) theta quintiles (5 classes)   -> XGBoost classification, macro-F1
      (directly comparable with the 5 profile classes)
"""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error, f1_score, accuracy_score, cohen_kappa_score

WD = Path(os.environ.get("THESIS_DIR", "."))
OUT = WD / "results" / "stage4_level_contrast"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026

ctx_dev = pd.read_csv(WD / "data/context_dev.csv"); ctx_pse = pd.read_csv(WD / "data/context_pse.csv")
cls_dev = pd.read_csv(WD / "data/classes_dev.csv"); cls_pse = pd.read_csv(WD / "data/classes_pse.csv")
feats = [c for c in ctx_dev.columns if c.startswith(("S_", "C_"))]   # same predictors as the final model
X, Xp = ctx_dev[feats].to_numpy(float), ctx_pse[feats].to_numpy(float)
th, thp = cls_dev.theta.to_numpy(), cls_pse.theta.to_numpy()
y = cls_dev["class"].to_numpy() - 1
groups = (ctx_dev.IDCNTRY.astype(str) + "_" + ctx_dev.IDSCHOOL.astype(str)).to_numpy()

# identical outer split to Stage 4 (same splitter, same seed, same stratification target)
tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
# inner validation split for early stopping (by school)
itr, iva = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X[tr], groups=groups[tr]))
a, b = tr[itr], tr[iva]
params = dict(eta=0.05, max_depth=5, min_child_weight=10, subsample=0.8, colsample_bytree=0.6,
              tree_method="hist", seed=SEED, nthread=4)
res = {}

# (a) regression on theta
reg = xgb.train(dict(params, objective="reg:squarederror"), xgb.DMatrix(X[a], label=th[a], missing=np.nan), 3000,
                evals=[(xgb.DMatrix(X[b], label=th[b], missing=np.nan), "val")], early_stopping_rounds=50, verbose_eval=False)
for name, Xm, yt in [("dev_test", X[te], th[te]), ("palestine", Xp, thp)]:
    pr = reg.predict(xgb.DMatrix(Xm, missing=np.nan), iteration_range=(0, reg.best_iteration + 1))
    res[f"theta_R2_{name}"] = r2_score(yt, pr)
    res[f"theta_RMSE_{name}"] = float(np.sqrt(mean_squared_error(yt, pr)))
    res[f"theta_corr_{name}"] = float(np.corrcoef(yt, pr)[0, 1])

# (b) 5-class classification of theta quintiles (cut points from training data)
cuts = np.quantile(th[tr], [0.2, 0.4, 0.6, 0.8])
q, qp = np.digitize(th, cuts), np.digitize(thp, cuts)
clf = xgb.train(dict(params, objective="multi:softprob", num_class=5), xgb.DMatrix(X[a], label=q[a], missing=np.nan), 3000,
                evals=[(xgb.DMatrix(X[b], label=q[b], missing=np.nan), "val")], early_stopping_rounds=50, verbose_eval=False)
for name, Xm, yt in [("dev_test", X[te], q[te]), ("palestine", Xp, qp)]:
    pr = clf.predict(xgb.DMatrix(Xm, missing=np.nan), iteration_range=(0, clf.best_iteration + 1)).argmax(1)
    res[f"quintile_macroF1_{name}"] = f1_score(yt, pr, average="macro")
    res[f"quintile_accuracy_{name}"] = accuracy_score(yt, pr)
    res[f"quintile_kappa_{name}"] = cohen_kappa_score(yt, pr)
    res[f"quintile_kappa_quadratic_{name}"] = cohen_kappa_score(yt, pr, weights="quadratic")
res["palestine_quintile_distribution"] = np.bincount(qp, minlength=5).tolist()

json.dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, open(OUT / "level_contrast.json", "w"), indent=2)
for k, v in res.items():
    print(f"{k:40s} {v}")
