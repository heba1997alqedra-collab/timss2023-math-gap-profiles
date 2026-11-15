"""Figure 4.1: overview of the two-phase research design (minimal; method details are left to Sections 4.5-4.8)."""
from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(os.environ.get("THESIS_DIR", ".")) / "results/ch5/fig4_1_design.png"
plt.rcParams.update({"font.family": "Times New Roman"})
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(8, 92); ax.axis("off")
DARK, MID = "#1f3b57", "#d9e2ec"


def box(x, y, w, h, title, size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=MID, ec=DARK, lw=1.2))
    ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, fontweight="bold", color=DARK)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=DARK))


def frame(y, h, title, subtitle):
    ax.add_patch(FancyBboxPatch((1, y), 98, h, boxstyle="round,pad=0.4,rounding_size=2", fc="white", ec=DARK, lw=1.6))
    ax.text(3, y + h - 2.5, title, fontsize=11.5, fontweight="bold", color=DARK, va="top")
    ax.text(3, y + h - 9.5, subtitle, fontsize=8.8, color="#333333", va="top")


# Phase 1
frame(55, 36, "Phase 1: Framework development", "Five lower-middle-income education systems (TIMSS 2023, Grade 8)")
for i, t in enumerate(["Stage 1: Diagnosis", "Stage 2: Prediction", "Stage 3: Explanation"]):
    box(3 + i * 32.5, 58, 29, 16, t)
arrow(32.4, 66, 35.1, 66); arrow(64.9, 66, 67.6, 66)
arrow(50, 54, 50, 47.5)
# Phase 2
frame(10, 36, "Phase 2: External validation (transportability assessment)",
      "Palestine (TIMSS 2023, Grade 8)")
for i, t in enumerate(["Classification", "Profile transfer", "Prediction", "Explanation"]):
    box(3 + i * 24, 13, 22, 16, t, size=10)
plt.savefig(OUT, dpi=300, bbox_inches="tight"); print("saved", OUT)
