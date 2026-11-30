"""How much does epoch-level evaluation inflate results? (reproduces the base paper's protocol)

Same children, same features, same XGBoost. Only the evaluation changes:
  (a) epoch-wise   : 2-s epochs shuffled into folds -> one child's epochs land in train AND test
  (b) subject-wise : all epochs of a child stay in one fold (GroupKFold)
Also compares Mann-Whitney p-values computed on epochs vs on children.

Outputs: reports/leakage.json, reports/figures/fig_leakage.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg import microstates as M  # noqa: E402

REP = C.ROOT / "reports"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300, "savefig.bbox": "tight"})


def epoch_rows(sub, maps):
    x, info = M.load_subject(sub)
    return epoch_rows_from(x, info, maps, sub)


def epoch_rows_from(x, info, maps, sub):
    """Per-epoch microstate features: temporal + transitions + state-specific band power."""
    sf = info["sfreq"]
    xs = M.ms_band(x, sf)
    env = M.band_envelopes(x, sf)
    min_seg = int(round(M.MIN_SEG_MS / 1000 * sf))
    rows = []
    for i, e in enumerate(xs):
        lab, _ = M.backfit(e, maps, min_seg)
        runs = M._runs(lab)
        f = {"participant_id": sub}
        for k, name in enumerate(M.STATES):
            d = [ln / sf * 1000 for _, l, ln in runs[1:-1] if l == k]
            f[f"{name}_duration_ms"] = np.mean(d) if d else 0.0
            f[f"{name}_coverage"] = (lab == k).mean()
            f[f"{name}_occurrence_per_s"] = len(d) / (len(lab) / sf)
        seq = [l for _, l, _ in runs]
        tr = np.zeros((4, 4))
        for a, b in zip(seq[:-1], seq[1:]):
            tr[a, b] += 1
        for a in range(4):
            for b in range(4):
                if a != b:
                    f[f"trans_{a}{b}"] = tr[a, b] / tr[a].sum() if tr[a].sum() else 0.0
        for band, pw in env.items():
            ov = pw[i].mean()
            for k, name in enumerate(M.STATES):
                m = lab == k
                f[f"{name}_{band}"] = np.log(pw[i][m].mean() / ov) if m.any() else 0.0
        rows.append(f)
    return rows


def cv_auc(X, y, cv, groups=None):
    p = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, random_state=C.SEED, n_jobs=8, eval_metric="logloss")
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def main():
    sp = json.loads(C.SPLITS.read_text())
    labels = pd.Series(sp["labels"])
    maps = np.load(C.DERIV / "features" / "templates_all.npy")
    rows = sum(Parallel(n_jobs=8)(delayed(epoch_rows)(s, maps) for s in labels.index), [])
    df = pd.DataFrame(rows)
    df.to_csv(C.DERIV / "features" / "epoch_features.csv", index=False)
    y = df["participant_id"].map(labels).values
    g = df["participant_id"].values
    X = df.drop(columns="participant_id").values
    print(f"{len(df)} epochs from {labels.size} children, {X.shape[1]} features")

    out = {"n_epochs": len(df), "n_children": int(labels.size)}
    p_ep = cv_auc(X, y, StratifiedKFold(10, shuffle=True, random_state=C.SEED))
    p_sub = cv_auc(X, y, StratifiedGroupKFold(10, shuffle=True, random_state=C.SEED), g)
    for name, p in [("epoch_wise", p_ep), ("subject_wise", p_sub)]:
        child = pd.DataFrame({"g": g, "p": p, "y": y}).groupby("g").mean()
        out[name] = {"epoch_accuracy": accuracy_score(y, p >= 0.5), "epoch_auc": roc_auc_score(y, p),
                     "child_accuracy": accuracy_score(child["y"], child["p"] >= 0.5),
                     "child_auc": roc_auc_score(child["y"], child["p"])}
        print(name, {k: round(v, 3) for k, v in out[name].items()})

    # p-values: epochs treated as independent samples vs one value per child
    feats = [c for c in df.columns if c != "participant_id"]
    child = df.groupby("participant_id")[feats].mean()
    yc = child.index.map(labels).values
    pe = [stats.mannwhitneyu(df.loc[y == 1, c], df.loc[y == 0, c]).pvalue for c in feats]
    pc = [stats.mannwhitneyu(child.loc[yc == 1, c], child.loc[yc == 0, c]).pvalue for c in feats]
    out["pvalues"] = {"min_p_epoch_level": float(np.min(pe)), "min_p_child_level": float(np.min(pc)),
                      "n_p_below_0.05_epoch_level": int(np.sum(np.array(pe) < 0.05)),
                      "n_p_below_0.05_child_level": int(np.sum(np.array(pc) < 0.05)), "n_features": len(feats)}
    print(out["pvalues"])
    (REP / "leakage.json").write_text(json.dumps(out, indent=2, default=float))

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    vals = [out["epoch_wise"]["epoch_accuracy"], out["subject_wise"]["epoch_accuracy"]]
    aucs = [out["epoch_wise"]["epoch_auc"], out["subject_wise"]["epoch_auc"]]
    xs = np.arange(2)
    ax.bar(xs - 0.18, vals, 0.36, label="Accuracy", color="#4C72B0")
    ax.bar(xs + 0.18, aucs, 0.36, label="AUC", color="#DD8452")
    for i in range(2):
        ax.text(i - 0.18, vals[i] + 0.01, f"{vals[i]:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.18, aucs[i] + 0.01, f"{aucs[i]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xs, ["Epoch-wise split\n(child in train & test)", "Subject-wise split\n(child in one fold)"])
    ax.axhline(0.5, c="grey", lw=0.6, ls="--"); ax.set_ylim(0.3, 1.05); ax.legend(fontsize=7, loc="upper right")
    fig.savefig(REP / "figures" / "fig_leakage.png"); plt.close(fig)


if __name__ == "__main__":
    main()
