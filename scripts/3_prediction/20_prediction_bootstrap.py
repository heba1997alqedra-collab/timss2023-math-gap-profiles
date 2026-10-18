"""School-cluster bootstrap confidence intervals for the predictive metrics (no retraining): schools of the
development test set and of Palestine are resampled with replacement, and macro-F1, kappa, expected accuracy and
its difference from chance are recomputed for the main model (stage4_SC_soft).
Usage: python 20_prediction_bootstrap.py      Output: results/ch5/prediction_bootstrap_ci.csv"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold

WD = Path(os.environ.get("THESIS_DIR", ".")); RES = WD / "results/stage4_SC_soft"
cfg = json.load(open(RES / "model_config.json")); feats = cfg["features"]
bst = xgb.Booster(); bst.load_model(str(RES / "xgb_focal_model.json"))


def load(sample):
    ctx = pd.read_csv(WD / f"data/context_{sample}.csv"); cls = pd.read_csv(WD / f"data/classes_{sample}.csv")
    return ctx, cls


def predict(X):
    z = bst.predict(xgb.DMatrix(X, missing=np.nan), output_margin=True).reshape(len(X), 5)
    return z.argmax(1)


ctx, cls = load("dev")
X = ctx[feats].to_numpy(dtype=float); y = cls["class"].to_numpy() - 1
g = (ctx.IDCNTRY.astype(str) + "_" + ctx.IDSCHOOL.astype(str)).to_numpy()
tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026).split(X, y, g))
W = cls.filter(like="post_").to_numpy()
sets = {"Development test set": (predict(X[te]), y[te], W[te], g[te])}
cp, cl = load("pse")
sets["Palestine"] = (predict(cp[feats].to_numpy(dtype=float)), cl["class"].to_numpy() - 1, cl.filter(like="post_").to_numpy(),
                     cp.IDSCHOOL.astype(str).to_numpy())


def metrics(pr, yt, Wt):
    exp = Wt[np.arange(len(pr)), pr].mean(); chance = (Wt * Wt.mean(0)).sum(1).mean()
    return {"macro_F1": f1_score(yt, pr, average="macro"), "kappa": cohen_kappa_score(yt, pr),
            "expected_accuracy": exp, "chance": chance, "expected_minus_chance": exp - chance}


rng = np.random.default_rng(2026); B = 1000; rows = []
for name, (pr, yt, Wt, gg) in sets.items():
    est = metrics(pr, yt, Wt)
    schools = np.unique(gg); idx = {s: np.where(gg == s)[0] for s in schools}
    boots = []
    for b in range(B):
        pick = rng.choice(schools, len(schools), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        boots.append(metrics(pr[ii], yt[ii], Wt[ii]))
    bd = pd.DataFrame(boots)
    for k, v in est.items():
        rows.append({"sample": name, "metric": k, "estimate": round(v, 4),
                     "ci_low": round(bd[k].quantile(.025), 4), "ci_high": round(bd[k].quantile(.975), 4)})
out = pd.DataFrame(rows); out.to_csv(WD / "results/ch5/prediction_bootstrap_ci.csv", index=False)
print(out.to_string(index=False))
