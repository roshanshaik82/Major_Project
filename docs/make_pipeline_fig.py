"""Draws the method overview figure (reports/figures/fig_pipeline.png)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures" / "fig_pipeline.png"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})

boxes = [
    ("Resting EEG\n64 ch, 512 Hz", "#E8EEF7"),
    ("Cleaning\nnotch, 1-100 Hz,\nbad channels,\nICA + ICLabel", "#E8EEF7"),
    ("2-s epochs\n1-45 Hz, 256 Hz,\n150 µV rejection", "#E8EEF7"),
    ("Microstates\n2-20 Hz, GFP peaks,\nmod. K-means (K=4)\nin training fold", "#FCEBD9"),
    ("57 features\ntemporal, transition,\ncomplexity,\nstate spectral", "#FCEBD9"),
    ("Classifiers\nLR, SVM, RF,\nXGBoost, LightGBM\n+ baselines", "#E3F1E5"),
    ("Evaluation\nsubject-wise CV,\npermutation test,\nSHAP, FDR stats", "#E3F1E5"),
]
fig, ax = plt.subplots(figsize=(3.5, 3.6))
ax.set_xlim(0, 2)
ax.set_ylim(0, 4)
ax.axis("off")
w, h = 0.84, 0.76
pos = [(0, 3), (1, 3), (1, 2), (0, 2), (0, 1), (1, 1), (1, 0)]      # snake down the column
centers = []
for (cx, cy), (txt, col) in zip(pos, boxes):
    x, y = cx + 0.09, cy + 0.11
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.05", fc=col, ec="#4A4A4A", lw=0.7))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", linespacing=1.2)
    centers.append((x, y))
for i in range(len(boxes) - 1):
    (x0, y0), (x1, y1) = centers[i], centers[i + 1]
    if y0 == y1 and x1 > x0:
        a, b = (x0 + w, y0 + h / 2), (x1, y1 + h / 2)
    elif y0 == y1:
        a, b = (x0, y0 + h / 2), (x1 + w, y1 + h / 2)
    else:
        a, b = (x0 + w / 2, y0), (x1 + w / 2, y1 + h)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#4A4A4A"))
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("wrote", OUT)
