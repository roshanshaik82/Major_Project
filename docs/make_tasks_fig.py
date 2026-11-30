"""Figure for the paradigm experiment: best AUC per paradigm, the two fusions and the in-fold choice."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
R = json.loads((REP / "tasks_results.json").read_text())
N = json.loads((REP / "nested_selection.json").read_text())
plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300, "savefig.bbox": "tight"})

best = lambda keys: max(keys, key=lambda k: k[1])[1]
single = [(t, best([(k, v["auc"]) for k, v in R["single"].items() if k.split("|")[1] == t])) for t in R["tasks"]]
early = best([(k, v["auc"]) for k, v in R["fusion"].items() if "|early|" in k])
late = best([(k, v["auc"]) for k, v in R["fusion"].items() if "|late|" in k])
labels = [t if t != "Beepflash" else "Beep-\nFlash" for t, _ in single] + ["Early\nfusion", "Late\nfusion", "Task chosen\nin-fold"]
vals = [v for _, v in single] + [early, late, N["auc"]]
cols = ["#7A8794"] * len(single) + ["#0E6B73", "#0E6B73", "#A23B52"]

fig, ax = plt.subplots(figsize=(7.4, 2.9))
ax.bar(range(len(vals)), vals, color=cols, width=0.7)
ax.axhline(0.5, color="k", lw=0.8, ls=":")
sex = R["sex_only"]["auc"]
ax.axhline(sex, color="#C9862B", lw=1, ls="--")
ax.text(len(vals) - 0.6, sex + 0.008, f"sex only ({sex:.2f})", ha="right", fontsize=7, color="#8A5A12")
for i, v in enumerate(vals):
    ax.text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(vals)), labels, fontsize=8)
ax.set_ylim(0.3, 0.8)
ax.set_ylabel("AUC (participant-level CV)")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(REP / "figures" / "tasks_auc.png")
print("wrote reports/figures/tasks_auc.png")
