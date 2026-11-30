"""Sheffield summary figure from reports/sheffield.json (participant-level accuracy in every bar)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REP = Path(__file__).resolve().parents[1] / "reports"


def make(R=None):
    R = R or json.loads((REP / "sheffield.json").read_text())
    ep, cv = R["epoch_protocol"], R["subject_wise_cv"]
    best = max(("LR", "RF", "XGBoost"), key=lambda k: cv[k]["accuracy"])
    labels = ["Epochs split\n(leaky)", "People split\n(epoch model)", f"People split\n({best}, 57 feats)", "Cap type\nonly"]
    vals = [ep["epoch_wise"]["child_accuracy"], ep["subject_wise"]["child_accuracy"],
            cv[best]["accuracy"], cv["cap_only"]["accuracy"]]
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.bar(range(4), vals, color=["#C44E52", "#4C72B0", "#4C72B0", "#8C8C8C"], width=0.65)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.5, c="grey", lw=0.6, ls="--")
    ax.axhline(0.8087, c="k", lw=0.8, ls=":")
    ax.text(3.45, 0.815, "80.87% reported in [6]", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(4), labels, fontsize=6.5)
    ax.set_ylim(0.3, 0.9); ax.set_ylabel("Participant-level accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REP / "figures" / "fig_sheffield.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    make()
