"""Chapter 5 additions from the saved SHAP values of the profile model (feature set SC):
  1. direction of association, per class, for the leading predictors (correlation of value and SHAP value)
  2. dependence plot of the leading continuous student predictor, one panel per class
  3. local explanation of one test-set student (the student with the most confident correct prediction)
Usage: python 18_ch5_shap_extras.py     Output: results/ch5/"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

WD = Path(os.environ.get("THESIS_DIR", "."))
OUT = WD / "results/ch5"
RES = WD / "results/stage4_SC_soft"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
cfg = json.load(open(RES / "model_config.json"))
feats = cfg["features"]
ctx = pd.read_csv(WD / "data/context_dev.csv"); cls = pd.read_csv(WD / "data/classes_dev.csv")
X = ctx[feats].to_numpy(dtype=float); y = cls["class"].to_numpy() - 1
groups = (ctx.IDCNTRY.astype(str) + "_" + ctx.IDSCHOOL.astype(str)).to_numpy()
tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026).split(X, y, groups))   # same split as 05
Xte, yte = X[te], y[te]
sv = np.load(RES / "shap_dev_test.npy")
assert sv.shape[0] == len(te)
imp = pd.read_csv(RES / "shap_importance.csv")
SHORT = {"C_BCBG06C": "Instructional days per week", "S_ITSEX": "Student sex (boy)", "C_BCBG21B": "Months closed, COVID-19",
         "S_BSBGSCM": "Confidence in mathematics", "C_BCBG04": "Students not speaking test language (%)",
         "C_BCBG06A": "Instructional days per year", "C_BCBG07": "Number of computers", "S_BSBM18": "Works on own less often",
         "S_BSBGSLM": "Like learning mathematics", "C_BCBGEAS": "Emphasis on academic success"}

# ---- 1. direction per class ------------------------------------------------------------------------
top = imp.sort_values("overall", ascending=False).variable.head(10).tolist()
rows = []
for v in top:
    j = feats.index(v); x = Xte[:, j]; ok = ~np.isnan(x)
    r = [np.corrcoef(x[ok], sv[ok, j, k])[0, 1] for k in range(5)]
    rows.append([v, SHORT.get(v, v)] + [round(c, 2) for c in r] + [round(float(np.abs(sv[:, j, :]).mean(0).max()), 4)])
dirs = pd.DataFrame(rows, columns=["variable", "label"] + [f"class_{k+1}" for k in range(5)] + ["max_class_mean_abs_shap"])
dirs.to_csv(OUT / "shap_profile_directions.csv", index=False)
print(dirs.to_string(index=False))

# ---- 2. dependence plot: confidence in mathematics, five classes ------------------------------------
v = "S_BSBGSCM"; j = feats.index(v); x = Xte[:, j]
fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), sharey=True)
for k, ax in enumerate(axes):
    ax.scatter(x, sv[:, j, k], s=2, alpha=0.25, color="#333333")
    ax.axhline(0, color="#999999", lw=0.6); ax.set_title(f"Class {k + 1}", fontsize=10)
    ax.set_xlabel("Confidence in mathematics")
axes[0].set_ylabel("SHAP value (log-odds)")
plt.tight_layout(); plt.savefig(OUT / "fig5_7_dependence_confidence.png", dpi=300); plt.close()

# ---- 3. local explanation ----------------------------------------------------------------------------
bst = xgb.Booster(); bst.load_model(str(RES / "xgb_focal_model.json"))
z = bst.predict(xgb.DMatrix(Xte, missing=np.nan), output_margin=True).reshape(len(Xte), 5)
p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
pred = p.argmax(1)
cand = np.where(pred == yte)[0]
i = cand[np.argmax(p[cand, pred[cand]])]
k = pred[i]
contrib = pd.DataFrame({"variable": feats, "value": Xte[i], "shap": sv[i, :, k]})
contrib["abs"] = contrib.shap.abs()
c10 = contrib.sort_values("abs", ascending=False).head(8)
lab = json.load(open(WD / "data/var_labels.json", encoding="utf-8"))
c10["label"] = [SHORT.get(vv, lab.get(vv, vv).split("] ")[-1].replace("GEN | ", "").replace("MAT | ", "").title()[:45]) for vv in c10.variable]
c10.to_csv(OUT / "shap_local_example.csv", index=False)
print("\nlocal example: test student", i, "predicted and modal class", k + 1, "probability", round(float(p[i, k]), 3),
      "base value", round(float(z[:, k].mean()), 3), "sum of SHAP", round(float(sv[i, :, k].sum()), 3))
print(c10[["label", "value", "shap"]].round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(6.2, 3.2))
c = c10[::-1]
ax.barh(range(len(c)), c.shap, color=["#2b2b2b" if s > 0 else "#a6a6a6" for s in c.shap])
ax.set_yticks(range(len(c))); ax.set_yticklabels([f"{l} = {val:g}" for l, val in zip(c.label, c.value.round(2))], fontsize=9)
ax.axvline(0, color="black", lw=0.8); ax.set_xlabel(f"SHAP value for Class {k + 1} (log-odds)")
plt.tight_layout(); plt.savefig(OUT / "fig5_8_local_example.png", dpi=300); plt.close()
json.dump({"index_in_test": int(i), "class": int(k + 1), "prob": float(p[i, k]), "n_correct_confident": int(len(cand))},
          open(OUT / "shap_local_example.json", "w"))

# ---- readable labels for the local example (values decoded from the TIMSS codebook) -------------------
READ = {"C_BCBG12F": "School: parental commitment very high", "C_BCBG21B": "School closed 4 to 6 months (COVID-19)",
        "C_BCBG20B": "Principal holds a master's in leadership", "C_BCBG07": "Computers in school: 55",
        "S_BSBM18": "Works on own in every or almost every lesson", "S_ITSEX": "Sex: girl",
        "S_BSBGSCM": "Confidence in mathematics: 15.6 (high)", "C_BCDGTIHY": "Instructional hours per year: 986"}
c = c10[::-1]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.barh(range(len(c)), c.shap, color=["#2b2b2b" if s > 0 else "#a6a6a6" for s in c.shap])
ax.set_yticks(range(len(c))); ax.set_yticklabels([READ.get(vv, l) for vv, l in zip(c.variable, c.label)], fontsize=9)
ax.axvline(0, color="black", lw=0.8); ax.set_xlabel(f"SHAP value for Class {k + 1} (log-odds)")
plt.tight_layout(); plt.savefig(OUT / "fig5_8_local_example.png", dpi=300); plt.close()
