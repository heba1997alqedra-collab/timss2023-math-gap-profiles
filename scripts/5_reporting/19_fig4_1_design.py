"""Figure 4.1: overview of the two-phase research design (replaces the earlier drawing)."""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(os.environ.get("THESIS_DIR", ".")) / "results/ch5/fig4_1_design.png"
plt.rcParams.update({"font.family": "Times New Roman"})
fig, ax = plt.subplots(figsize=(7.2, 5.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
DARK, MID, LIGHT = "#1f3b57", "#d9e2ec", "#f3f6f9"


def box(x, y, w, h, title, body, fc=LIGHT, ec=DARK, tsize=10.5, bsize=8.6, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=DARK)
    ax.text(x + w / 2, y + h - 7.6, body, ha="center", va="top", fontsize=bsize, color="#222222", linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=DARK))


# Phase 1 frame
ax.add_patch(FancyBboxPatch((1, 41), 98, 57, boxstyle="round,pad=0.4,rounding_size=2", fc="white", ec=DARK, lw=1.6))
ax.text(3, 96.2, "Phase 1: Framework development", fontsize=11.5, fontweight="bold", color=DARK, va="top")
ax.text(3, 92.2, "Jordan, Morocco, Iran, Uzbekistan, and Côte d'Ivoire (lower-middle-income; TIMSS 2023, Grade 8)",
        fontsize=8.8, color="#333333", va="top")
box(3, 60, 29, 28.5, "Stage 1: Diagnosis",
    "Latent class model with a\ncontinuous proficiency factor\n\nItem-level responses\n→ knowledge gap profiles\n(relative strengths and gaps)", fc=MID)
box(35.5, 60, 29, 28.5, "Stage 2: Prediction",
    "XGBoost with focal loss,\nposterior-weighted training\n\nStudent and school variables\n→ predicted profile", fc=MID)
box(68, 60, 29, 28.5, "Stage 3: Explanation",
    "SHAP (TreeSHAP)\n\nGlobal, class-specific, and\nlocal explanations;\ncomparison with a\nproficiency model", fc=MID)
arrow(32.4, 73, 35.1, 73); arrow(64.9, 73, 67.6, 73)
box(3, 42.8, 94, 14.5, "Robustness checks",
    "Bootstrap, simulation, additional random starts, leave-one-country-out, unanswered-item rule, mode DIF;\n"
    "baseline models, teacher variables, leave-one-country-out prediction", fc=LIGHT, tsize=9.5, bsize=8.2, lw=0.9)
arrow(50, 40.6, 50, 35.2)
# Phase 2 frame
ax.add_patch(FancyBboxPatch((1, 2), 98, 32, boxstyle="round,pad=0.4,rounding_size=2", fc="white", ec=DARK, lw=1.6))
ax.text(3, 32.2, "Phase 2: External validation (transportability assessment)", fontsize=11.5, fontweight="bold", color=DARK, va="top")
ax.text(3, 28.2, "Palestine (TIMSS 2023, Grade 8); all parameters estimated in Phase 1 applied without re-estimation",
        fontsize=8.8, color="#333333", va="top")
for i, (t, b) in enumerate([("Classification", "Profiles with fixed\nparameters; entropy"),
                            ("Profile transfer", "Palestine-own profiles;\nparametric bootstrap"),
                            ("Prediction", "Trained model applied\nunchanged"),
                            ("Explanation", "SHAP rankings compared\nwith Phase 1")]):
    box(3 + i * 24, 4, 22, 19, t, b, fc=MID, tsize=9.8, bsize=8.4)
plt.savefig(OUT, dpi=300, bbox_inches="tight"); print("saved", OUT)
