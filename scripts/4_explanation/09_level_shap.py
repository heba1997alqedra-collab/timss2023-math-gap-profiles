"""
SHAP for the overall LEVEL model, and comparison with the gap-profile model.

The same contextual predictors (student + school), the same school-level
train/test split and the same tuning procedure (Optuna, 5-fold school-grouped CV)
are used to predict overall mathematics level (theta from the diagnostic model).
SHAP is then computed on the development test set and on Palestine, and the
importance ranking is set beside the ranking from the gap-profile model:
which contextual factors matter for HOW WELL a student does, and which for
WHERE the gap lies.
Output: results/stage5_level_shap/ (level_model.json, shap_level_vs_profile.csv, shap_summary.json, plots)
        -> Table 5.16, Figure 5.6, Sec. 5.5.3 (and the note to Table 5.12)
Parts 1-3 take a long time (25 Optuna trials); to follow the results, run part 4 only.
Numbers reported in the thesis are marked "-> Sec. x.y" in the comments.
"""
from pathlib import Path
import os
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import r2_score, mean_squared_error

WD = Path(os.environ.get("THESIS_DIR", "."))
OUT = WD / "results" / "stage5_level_shap"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_TRIALS = 2026, 25                              # 25 Optuna configurations

# ---- 1. data, split and tuning of the level model -----------------------------------------------
ctx_dev = pd.read_csv(WD / "data/context_dev.csv"); ctx_pse = pd.read_csv(WD / "data/context_pse.csv")
cls_dev = pd.read_csv(WD / "data/classes_dev.csv"); cls_pse = pd.read_csv(WD / "data/classes_pse.csv")
labels = json.load(open(WD / "data/var_labels.json", encoding="utf-8"))
feats = [c for c in ctx_dev.columns if c.startswith(("S_", "C_"))]   # the same 207 predictors
X, Xp = ctx_dev[feats].to_numpy(float), ctx_pse[feats].to_numpy(float)
th, thp = cls_dev.theta.to_numpy(), cls_pse.theta.to_numpy()   # target: overall proficiency theta
ycls = cls_dev["class"].to_numpy() - 1
groups = (ctx_dev.IDCNTRY.astype(str) + "_" + ctx_dev.IDSCHOOL.astype(str)).to_numpy()

# identical outer split to the profile model (same splitter, seed and stratification target)
tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, ycls, groups))
Xtr, ytr, gtr, Xte, yte = X[tr], th[tr], groups[tr], X[te], th[te]
inner = list(GroupKFold(n_splits=5).split(Xtr, ytr, gtr))   # 5-fold CV by school inside the training set


def objective(trial):                                  # one configuration -> mean CV RMSE (lower = better)
    p = dict(objective="reg:squarederror", tree_method="hist", seed=SEED, nthread=4,
             eta=trial.suggest_float("eta", 0.03, 0.3, log=True), max_depth=trial.suggest_int("max_depth", 2, 8),
             min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
             subsample=trial.suggest_float("subsample", 0.5, 1.0),
             colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
             reg_lambda=trial.suggest_float("lambda", 1e-2, 50, log=True))   # same ranges as the profile model (Table 4.3)
    sc, rounds = [], []
    for a, b in inner:
        m = xgb.train(p, xgb.DMatrix(Xtr[a], label=ytr[a], missing=np.nan), 2000,
                      evals=[(xgb.DMatrix(Xtr[b], label=ytr[b], missing=np.nan), "val")],
                      early_stopping_rounds=30, verbose_eval=False)
        sc.append(m.best_score); rounds.append(m.best_iteration + 1)
    trial.set_user_attr("n_rounds", int(np.mean(rounds)))
    return float(np.mean(sc))


t0 = time.time()
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS)
bp = dict(study.best_params); bp["reg_lambda"] = bp.pop("lambda")
n_rounds = study.best_trial.user_attrs["n_rounds"]
print(f"Optuna: best CV RMSE = {study.best_value:.4f} ({(time.time() - t0) / 60:.0f} min), rounds = {n_rounds}")
model = xgb.train(dict(bp, objective="reg:squarederror", tree_method="hist", seed=SEED, nthread=4),
                  xgb.DMatrix(Xtr, label=ytr, missing=np.nan), n_rounds)
model.save_model(str(OUT / "xgb_level_model.json"))   # overwrites the saved model

perf = {}
for name, Xm, yt in [("dev_test", Xte, yte), ("palestine", Xp, thp)]:
    pr = model.predict(xgb.DMatrix(Xm, missing=np.nan))
    perf[name] = dict(R2=r2_score(yt, pr), RMSE=float(np.sqrt(mean_squared_error(yt, pr))),
                      corr=float(np.corrcoef(yt, pr)[0, 1]), N=int(len(yt)))
json.dump(dict(performance=perf, params=bp, n_rounds=n_rounds, cv_rmse=study.best_value), open(OUT / "level_model.json", "w"), indent=2)
print(json.dumps(perf, indent=1))

# ---- 2. SHAP ---------------------------------------------------------------------------
ex = shap.TreeExplainer(model)
sv_te, sv_ps = ex.shap_values(Xte), ex.shap_values(Xp)   # one value per student and predictor, on the theta scale
names = [labels.get(f, f)[:58] for f in feats]
imp = pd.DataFrame({"variable": feats, "label": [labels.get(f, f) for f in feats],
                    "level_shap_dev": np.abs(sv_te).mean(0), "level_shap_pse": np.abs(sv_ps).mean(0)})
# direction: correlation between the feature value and its SHAP value (sign of the association)
def direction(Xm, sv):
    out = []
    for j in range(Xm.shape[1]):
        ok = ~np.isnan(Xm[:, j])
        out.append(np.corrcoef(Xm[ok, j], sv[ok, j])[0, 1] if ok.sum() > 10 and np.std(Xm[ok, j]) > 0 and np.std(sv[ok, j]) > 0 else np.nan)
    return np.array(out)
imp["direction_dev"] = direction(Xte, sv_te); imp["direction_pse"] = direction(Xp, sv_ps)
imp["level_rank_dev"] = imp.level_shap_dev.rank(ascending=False).astype(int)
imp["level_rank_pse"] = imp.level_shap_pse.rank(ascending=False).astype(int)
prof = pd.read_csv(WD / "results/stage4_SC_soft/shap_importance.csv")[["variable", "overall", "rank_dev", "rank_PSE"]]   # profile-model importance (05)
prof.columns = ["variable", "profile_shap_dev", "profile_rank_dev", "profile_rank_pse"]
imp = imp.merge(prof, on="variable", how="left").sort_values("level_shap_dev", ascending=False)
imp.to_csv(OUT / "shap_level_vs_profile.csv", index=False)
summ = dict(level_rank_agreement_dev_vs_pse=float(imp[["level_shap_dev", "level_shap_pse"]].corr(method="spearman").iloc[0, 1]),
            level_top20_overlap_dev_vs_pse=int(len(set(imp.nsmallest(20, "level_rank_dev").variable) & set(imp.nsmallest(20, "level_rank_pse").variable))),
            rank_agreement_level_vs_profile=float(imp[["level_shap_dev", "profile_shap_dev"]].corr(method="spearman").iloc[0, 1]),   # do the two models rank predictors alike?
            top20_overlap_level_vs_profile=int(len(set(imp.nsmallest(20, "level_rank_dev").variable) & set(imp.nsmallest(20, "profile_rank_dev").variable))),
            max_level_shap=float(imp.level_shap_dev.max()), max_profile_shap=float(imp.profile_shap_dev.max()))
json.dump(summ, open(OUT / "shap_summary.json", "w"), indent=2)
print(json.dumps(summ, indent=1))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(imp[["label", "level_shap_dev", "direction_dev", "level_rank_pse", "profile_rank_dev"]].head(20).round(3).to_string(index=False))

# ---- 3. plots -----------------------------------------------------------------------------
for tag, sv, Xm in [("dev_test", sv_te, Xte), ("palestine", sv_ps, Xp)]:
    plt.figure()
    shap.plots.beeswarm(shap.Explanation(values=sv, data=Xm, feature_names=names), max_display=15, show=False)
    plt.title(f"Overall level: SHAP values ({tag.replace('_', ' ')})")
    plt.tight_layout(); plt.savefig(OUT / f"shap_level_beeswarm_{tag}.png", dpi=200, bbox_inches="tight"); plt.close()
for v in imp.variable.head(6):
    j = feats.index(v)
    plt.figure(figsize=(5, 4)); plt.scatter(Xte[:, j], sv_te[:, j], s=3, alpha=0.3); plt.axhline(0, color="grey", lw=0.8)
    plt.xlabel(labels.get(v, v)[:60]); plt.ylabel("SHAP value for overall level")
    plt.tight_layout(); plt.savefig(OUT / f"shap_level_dependence_{v}.png", dpi=200); plt.close()
# side-by-side bar chart: top 15 for level, with their importance in the profile model (each scaled to its own maximum)
top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 6)); yy = np.arange(len(top))
ax.barh(yy + 0.2, top.level_shap_dev / imp.level_shap_dev.max(), 0.4, label="Level model")
ax.barh(yy - 0.2, top.profile_shap_dev / imp.profile_shap_dev.max(), 0.4, label="Gap-profile model")
ax.set_yticks(yy); ax.set_yticklabels([t[:55] for t in top.label]); ax.set_xlabel("mean |SHAP|, relative to the top predictor of each model"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "shap_level_vs_profile_top15.png", dpi=200); plt.close()
print("Done:", OUT)

# ---- 4. Look at the saved results without re-running (safe, seconds) -----------------------------------
# Needs only the imports and the WD line at the top.
lm = json.load(open(WD / "results/stage5_level_shap/level_model.json"))
print({k: round(v["R2"], 3) for k, v in lm["performance"].items()}, lm["n_rounds"])   # -> R2 .44 / .33 (note to Table 5.12)
sm = json.load(open(WD / "results/stage5_level_shap/shap_summary.json"))
print({k: round(v, 3) for k, v in sm.items()})          # -> rho level vs profile .44; 9 shared in the top 20; max SHAP .086 vs .0078
print(round(sm["max_level_shap"] / sm["max_profile_shap"], 1))   # -> about eleven times larger (Sec. 5.5.3)
lv = pd.read_csv(WD / "results/stage5_level_shap/shap_level_vs_profile.csv")
print(lv[["label", "level_shap_dev", "direction_dev", "profile_rank_dev"]].head(10).round(3).to_string(index=False))
# -> Table 5.16: mean SHAP .086 ... .035; direction (+ = higher value, higher proficiency; mind the TIMSS coding); rank in profile model
cd = pd.read_csv(WD / "data/context_dev.csv")
print(cd.groupby("CNT")["C_BCBG20A"].apply(lambda s: round(s.isna().mean(), 2)))   # principal-qualification item missing in all of CIV (Sec. 5.5.3)
