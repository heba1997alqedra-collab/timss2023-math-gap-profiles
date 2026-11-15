"""School-cluster bootstrap confidence intervals for the predictive metrics (no retraining): schools of the
development test set and of Palestine are resampled with replacement, and macro-F1, kappa, expected accuracy and
its difference from chance are recomputed for the main model (stage4_SC_soft).
Usage: python 20_prediction_bootstrap.py      Output: results/ch5/prediction_bootstrap_ci.csv  -> Sec. 5.4.2
Part 1 takes a minute or two; part 2 collects the remaining figures of Sec. 5.4.2 and Tables 5.10-5.11.
Numbers reported in the thesis are marked "-> Sec. x.y" in the comments."""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold

WD = Path(os.environ.get("THESIS_DIR", ".")); RES = WD / "results/stage4_SC_soft"
cfg = json.load(open(RES / "model_config.json")); feats = cfg["features"]
bst = xgb.Booster(); bst.load_model(str(RES / "xgb_focal_model.json"))   # the saved main model: nothing is retrained


def load(sample):
    ctx = pd.read_csv(WD / f"data/context_{sample}.csv"); cls = pd.read_csv(WD / f"data/classes_{sample}.csv")
    return ctx, cls


def predict(X):                                        # predicted class = highest score
    z = bst.predict(xgb.DMatrix(X, missing=np.nan), output_margin=True).reshape(len(X), 5)
    return z.argmax(1)


# ---- 1. bootstrap over schools -------------------------------------------------------------------
ctx, cls = load("dev")
X = ctx[feats].to_numpy(dtype=float); y = cls["class"].to_numpy() - 1
g = (ctx.IDCNTRY.astype(str) + "_" + ctx.IDSCHOOL.astype(str)).to_numpy()
tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026).split(X, y, g))   # the same test schools as 05
W = cls.filter(like="post_").to_numpy()                # posterior probabilities
sets = {"Development test set": (predict(X[te]), y[te], W[te], g[te])}
cp, cl = load("pse")
sets["Palestine"] = (predict(cp[feats].to_numpy(dtype=float)), cl["class"].to_numpy() - 1, cl.filter(like="post_").to_numpy(),
                     cp.IDSCHOOL.astype(str).to_numpy())


def metrics(pr, yt, Wt):
    exp = Wt[np.arange(len(pr)), pr].mean()            # expected accuracy: average posterior of the predicted class
    chance = (Wt * Wt.mean(0)).sum(1).mean()           # the same for random predictions in proportion to class sizes
    return {"macro_F1": f1_score(yt, pr, average="macro"), "kappa": cohen_kappa_score(yt, pr),
            "expected_accuracy": exp, "chance": chance, "expected_minus_chance": exp - chance}


rng = np.random.default_rng(2026); B = 1000; rows = []   # 1,000 resamples
for name, (pr, yt, Wt, gg) in sets.items():
    est = metrics(pr, yt, Wt)
    schools = np.unique(gg); idx = {s: np.where(gg == s)[0] for s in schools}
    boots = []
    for b in range(B):
        pick = rng.choice(schools, len(schools), replace=True)   # draw schools with replacement
        ii = np.concatenate([idx[s] for s in pick])              # and take all their students
        boots.append(metrics(pr[ii], yt[ii], Wt[ii]))
    bd = pd.DataFrame(boots)
    for k, v in est.items():
        rows.append({"sample": name, "metric": k, "estimate": round(v, 4),
                     "ci_low": round(bd[k].quantile(.025), 4), "ci_high": round(bd[k].quantile(.975), 4)})   # 95% percentile interval
out = pd.DataFrame(rows); out.to_csv(WD / "results/ch5/prediction_bootstrap_ci.csv", index=False)   # overwrites (same values: fixed seed)
print(out.to_string(index=False))
# -> kappa .026 to .057; expected minus chance .022 to .029 (development test set, Sec. 5.4.2)

# ---- 2. Further figures of Sec. 5.4.2 (read from saved results; fast) --------------------------------
ceiling = {n: s[2].max(1).mean() for n, s in sets.items()}   # always predicting each student's most likely class
print({n: round(v, 3) for n, v in ceiling.items()})   # -> ceiling .360 (development) and .378 (Palestine)
ps = pd.read_csv(RES / "performance_summary.csv")
print(ps[["sample", "accuracy", "macro_F1", "weighted_F1", "cohen_kappa", "expected_accuracy_vs_posterior",
          "chance_expected_accuracy", "soft_cross_entropy", "baseline_cross_entropy_prior"]].round(3).to_string(index=False))
# -> weighted F1 .305 / .302; expected accuracy .239 / .236; chance .214; cross-entropy accuracy .378;
#    calibration: cross-entropy 1.601 against 1.573 for the class proportions
print(pd.read_csv(WD / "results/stage4_SCT_soft/performance_summary.csv")[["sample", "accuracy", "macro_F1", "cohen_kappa"]].head(2).round(3).to_string(index=False))
# -> Table 5.10, row "with teacher variables": .315 .239 .049 / .304 .209 .029 (Sec. 5.4.4)
print(pd.read_csv(RES / "per_class_palestine.csv").round(2).to_string(index=False))   # -> Table 5.11, Palestine columns
