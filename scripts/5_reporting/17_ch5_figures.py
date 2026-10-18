"""Figures for Chapter 5 (APA style: no titles inside the figure; captions are written in the thesis).
Usage: python 17_ch5_figures.py      Output: results/ch5/fig5_*.png"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WD = Path(os.environ.get("THESIS_DIR", "."))
OUT = WD / "results/ch5"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
DOM = ["Number", "Algebra", "Geometry and Measurement", "Data and Probability"]
DLAB = ["NUM", "ALG", "GEO", "DAT"]
GREY = "#4d4d4d"

# ---- Figure 5.1: information criteria by number of classes ----------------------------------------
fit = pd.read_csv(WD / "results/stage2/model_fit_table.csv")
fig, axes = plt.subplots(1, 3, figsize=(9, 3.0), sharex=True)
for ax, crit in zip(axes, ["AIC", "BIC", "SABIC"]):
    y = fit[crit] - fit[crit].min()
    ax.plot(fit.K, y, marker="o", color=GREY, lw=1.4)
    k = fit.K[fit[crit].idxmin()]
    ax.plot([k], [0], marker="o", ms=9, mfc="none", mec="black", mew=1.5)
    ax.set_title(crit, fontsize=11); ax.set_xticks(fit.K)
    ax.set_xlabel("Number of classes")
axes[0].set_ylabel("Difference from the minimum")
for ax in axes[1:]:
    ax.set_ylim(axes[0].get_ylim()) if False else None
plt.tight_layout(); plt.savefig(OUT / "fig5_1_information_criteria.png", dpi=300); plt.close()

# ---- Figure 5.2: the five profiles with 95% bootstrap intervals -------------------------------------
ci = pd.read_csv(WD / "results/stage2/bootstrap_delta_CI_K5.csv")
pi = pd.read_csv(WD / "results/stage2/bootstrap_pi_CI_K5.csv")
fig, axes = plt.subplots(1, 5, figsize=(11, 3.4), sharey=True)
for k, ax in enumerate(axes, start=1):
    d = ci[ci["class"] == k].set_index("domain").loc[DOM]
    x = np.arange(4)
    colors = ["#2b2b2b" if lo > 0 else ("#9a9a9a" if hi < 0 else "white") for lo, hi in zip(d.ci_low, d.ci_high)]
    ax.bar(x, d.delta, color=colors, edgecolor="black", lw=0.8, width=0.65)
    ax.errorbar(x, d.delta, yerr=[d.delta - d.ci_low, d.ci_high - d.delta], fmt="none", ecolor="black", capsize=3, lw=0.9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(DLAB, fontsize=10)
    ax.set_title(f"Class {k} ({100 * pi.pi[k - 1]:.1f}%)", fontsize=10.5)
axes[0].set_ylabel("Domain offset (logits)")
plt.tight_layout(); plt.savefig(OUT / "fig5_2_profiles_with_ci.png", dpi=300); plt.close()

# ---- Figure 5.3: development-phase vs Palestine-own offsets ------------------------------------------
po = pd.read_csv(WD / "results/stage3/palestine_own_profiles_delta.csv")
print("palestine_own_profiles_delta columns:", list(po.columns))
dev_cols = [c for c in po.columns if c.lower().startswith("development")]
pse_cols = [c for c in po.columns if c.lower().startswith("palestine")]
if dev_cols and pse_cols:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    xs = po[dev_cols].to_numpy().ravel(); ys = po[pse_cols].to_numpy().ravel()
    ax.scatter(xs, ys, color=GREY, s=28)
    lim = max(abs(xs).max(), abs(ys).max()) + 0.05
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="black", lw=0.8)
    ax.axhline(0, color="#bbbbbb", lw=0.6); ax.axvline(0, color="#bbbbbb", lw=0.6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Offset, development phase"); ax.set_ylabel("Offset re-estimated for Palestine")
    plt.tight_layout(); plt.savefig(OUT / "fig5_3_palestine_own_vs_development.png", dpi=300); plt.close()

# ---- Figure 5.4: predictive performance against reference points ------------------------------------
perf = pd.read_csv(WD / "results/stage4_SC_soft/performance_summary.csv")
rob = pd.read_csv(WD / "results/stage4_robustness/loco_and_logistic_performance.csv")
def get(sample, col="macro_F1"):
    return float(perf.loc[perf["sample"] == sample, col].iloc[0])
rows = [("Majority class", get("Development test | baseline: majority class"), get("Palestine | baseline: majority class")),
        ("Logistic regression", float(rob.query("model=='logistic' and sample=='Development test (main split)'").macro_F1.iloc[0]),
         float(rob.query("model=='logistic' and sample=='Palestine (main split)'").macro_F1.iloc[0])),
        ("XGBoost, cross-entropy", get("Development test | baseline: XGBoost cross-entropy"), get("Palestine | baseline: XGBoost cross-entropy")),
        ("XGBoost, focal loss", get("Development test"), get("Palestine"))]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
y = np.arange(len(rows))
ax.barh(y + 0.18, [r[1] for r in rows], height=0.34, color="#2b2b2b", label="Development test set")
ax.barh(y - 0.18, [r[2] for r in rows], height=0.34, color="#a6a6a6", label="Palestine")
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel("Macro-F1")
ax.legend(frameon=False, fontsize=9, loc="lower right")
plt.tight_layout(); plt.savefig(OUT / "fig5_4_prediction_vs_baselines.png", dpi=300); plt.close()
print("figures written to", OUT)

# ---- short labels for the leading predictors -------------------------------------------------------
SHORT = {"C_BCBG06C": "Instructional days per week (S)", "S_ITSEX": "Student sex", "C_BCBG21B": "Months closed, COVID-19 (S)",
         "S_BSBGSCM": "Confidence in mathematics", "C_BCBG04": "Students speaking test language (S)",
         "C_BCBG06A": "Instructional days per year (S)", "C_BCBG07": "Number of computers (S)", "S_BSBM18": "Work on own in lessons",
         "S_BSBGSLM": "Like learning mathematics", "C_BCBGEAS": "Emphasis on academic success (S)",
         "C_BCDGTIHY": "Instructional hours per year (S)", "C_BCBG17": "Principal's years of experience (S)",
         "S_BSDGEDUP": "Parents' highest education", "S_BSBG17F": "Had things stolen at school", "S_BSDAGE": "Student age",
         "C_BCBG20A": "Principal: leadership certificate (S)", "S_BSBG07": "Expected educational attainment",
         "C_BCBG20B": "Principal: master's in leadership (S)", "S_BSBG16A": "Like being in school", "S_BSBG10": "Frequency of absence",
         "C_BCBG12G": "Parental expectations (S)", "C_BCBG03B": "Economically affluent students (S)",
         "S_BSBM22B": "Mathematics harder for me", "C_BCBG03A": "Economically disadvantaged students (S)",
         "S_BSBG14C": "Agree: most important reason", "S_BSBGHER": "Home educational resources",
         "S_BSBG15E": "Participate in school activities", "C_BCBG20C": "Principal: doctorate in leadership (S)",
         "S_BSBG05D": "Internet access at home", "S_BSBGSB": "Student bullying scale", "C_BCBG10B": "High-speed internet (S)"}

# ---- Figure 5.5: profile model, top 15 predictors, development test set vs Palestine -------------
imp = pd.read_csv(WD / "results/stage4_SC_soft/shap_importance.csv").sort_values("overall", ascending=False).head(15)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 5.0))
y = np.arange(len(imp))
ax.barh(y + 0.2, imp.overall, height=0.38, color="#2b2b2b", label="Development test set")
ax.barh(y - 0.2, imp.overall_PSE, height=0.38, color="#a6a6a6", label="Palestine")
ax.set_yticks(y); ax.set_yticklabels([SHORT.get(v, v) for v in imp.variable], fontsize=9.5)
ax.set_xlabel("Mean |SHAP value| (log-odds, averaged over classes)")
ax.legend(frameon=False, fontsize=9, loc="lower right")
plt.tight_layout(); plt.savefig(OUT / "fig5_5_shap_profile_model.png", dpi=300); plt.close()

# ---- Figure 5.6: level model vs profile model, relative importance ---------------------------------
lv = pd.read_csv(WD / "results/stage5_level_shap/shap_level_vs_profile.csv").sort_values("level_shap_dev", ascending=False).head(15)
lv = lv.assign(level_rel=lv.level_shap_dev / lv.level_shap_dev.max(), prof_rel=lv.profile_shap_dev / imp.overall.max())[::-1]
fig, ax = plt.subplots(figsize=(6.4, 5.0))
y = np.arange(len(lv))
ax.barh(y + 0.2, lv.level_rel, height=0.38, color="#2b2b2b", label="Proficiency (level) model")
ax.barh(y - 0.2, lv.prof_rel, height=0.38, color="#a6a6a6", label="Profile model")
ax.set_yticks(y); ax.set_yticklabels([SHORT.get(v, v) for v in lv.variable], fontsize=9.5)
ax.set_xlabel("Mean |SHAP value| relative to the leading predictor of each model")
ax.legend(frameon=False, fontsize=9, loc="lower right")
plt.tight_layout(); plt.savefig(OUT / "fig5_6_shap_level_vs_profile.png", dpi=300); plt.close()
print("figures 5.5 and 5.6 written")
