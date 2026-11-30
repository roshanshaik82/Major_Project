"""Train + evaluate all models with participant-level CV. Produces every number and figure
used in the paper/report, and saves the final model used by the UI.

Outputs:
  reports/results.json, reports/results.md, reports/figures/*.png (300 dpi)
  models/final_model.joblib
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg import microstates as M  # noqa: E402

warnings.filterwarnings("ignore")
FEAT = C.DERIV / "features"
REP = C.ROOT / "reports"
FIG = REP / "figures"
MODELS = C.ROOT / "models"
for d in (REP, FIG, MODELS):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300, "savefig.bbox": "tight"})

SP = json.loads(C.SPLITS.read_text())
LABELS = pd.Series(SP["labels"], name="asd")
PARTS = pd.read_csv(C.RAW / "participants.tsv", sep="\t", na_values=["n/a", "NAN", "NaN"]).set_index("participant_id")
INNER = StratifiedKFold(3, shuffle=True, random_state=C.SEED)
N_PERM = 200


def models():
    sc = StandardScaler()
    return {
        "LR": (make_pipeline(sc, LogisticRegression(max_iter=5000)),
               {"logisticregression__C": [0.01, 0.1, 1]}),
        "SVM": (make_pipeline(sc, SVC(kernel="rbf", probability=True, random_state=C.SEED)),
                {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]}),
        "RF": (RandomForestClassifier(n_estimators=500, random_state=C.SEED, n_jobs=4),
               {"max_depth": [3, None], "min_samples_leaf": [1, 5]}),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                  random_state=C.SEED, n_jobs=4, eval_metric="logloss"),
                    {"max_depth": [2, 3], "min_child_weight": [1, 5]}),
        "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, random_state=C.SEED, n_jobs=4, verbose=-1),
                     {"num_leaves": [4, 8], "min_child_samples": [5, 10]}),
    }


def fold_features(fold: int | str) -> pd.DataFrame:
    return pd.read_csv(FEAT / f"features_{fold if fold == 'all' else f'fold{fold}'}.csv").set_index("participant_id")


CONV = pd.read_csv(FEAT / "conventional.csv").set_index("participant_id")
DEMO = pd.DataFrame({"sex_male": (PARTS["sex"] == "m").astype(float)})


def columns(df: pd.DataFrame, groups: list[str]) -> list[str]:
    return [c for c in df.columns if any(M.FEATURE_GROUPS[g](c) for g in groups)]


def design(fold, featset: str) -> pd.DataFrame:
    """Feature matrix for every child, for one fold and one feature set."""
    ms = fold_features(fold)
    if featset == "sex_only":
        return DEMO.loc[ms.index]
    if featset == "conventional":
        return CONV.loc[ms.index]
    if featset == "microstate+conventional":
        return ms.join(CONV)
    groups = {"microstate": list(M.FEATURE_GROUPS)}.get(featset, featset.split("+"))
    return ms[columns(ms, groups)]


def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, yhat), "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "f1": f1_score(y, yhat),
            "auc": roc_auc_score(y, p)}


def run_cv(model_name: str, featset: str, tune=True, y_override=None, top_k: int | None = None):
    """Outer 5-fold participant CV. Returns out-of-fold probabilities (+ test-fold SHAP if asked)."""
    est, grid = models()[model_name]
    oof = pd.Series(np.nan, index=LABELS.index)
    shap_rows, fold_scores = [], []
    for f in SP["folds"]:
        X = design(f["fold"], featset)
        y = (y_override if y_override is not None else LABELS)
        Xtr, ytr = X.loc[f["train"]], y.loc[f["train"]].values
        Xte = X.loc[f["test"]]
        if top_k:                                   # SHAP-based selection INSIDE the training fold
            base = clone(est).fit(Xtr, ytr)
            sv = shap.TreeExplainer(base).shap_values(Xtr)
            keep = Xtr.columns[np.argsort(-np.abs(sv).mean(0))[:top_k]]
            Xtr, Xte = Xtr[keep], Xte[keep]
        m = GridSearchCV(clone(est), grid, cv=INNER, scoring="roc_auc", n_jobs=1).fit(Xtr, ytr).best_estimator_ \
            if tune else clone(est).fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        oof.loc[f["test"]] = p
        fold_scores.append(roc_auc_score(y.loc[f["test"]], p))
        if model_name == "XGBoost" and y_override is None and not top_k:
            shap_rows.append(pd.DataFrame(shap.TreeExplainer(m).shap_values(Xte), index=Xte.index, columns=Xte.columns))
    out = {"oof": oof, "fold_auc": fold_scores}
    if shap_rows:
        out["shap"] = pd.concat(shap_rows)
    return out


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def main():
    y = LABELS
    R: dict = {"n_children": {"ASD": int(y.sum()), "TD": int((1 - y).sum())}}

    # ---------------- 1. model comparison (all microstate features) + baselines
    print("1. model comparison")
    comp, oofs = {}, {}
    for mname in models():
        r = run_cv(mname, "microstate")
        comp[mname] = {**metrics(y, r["oof"]), "fold_auc_sd": float(np.std(r["fold_auc"]))}
        oofs[mname] = r["oof"]
        if "shap" in r:
            shap_oof = r["shap"]
        print(f"  {mname}: AUC={comp[mname]['auc']:.3f} bACC={comp[mname]['balanced_accuracy']:.3f}")
    for base, mname in [("sex_only", "LR"), ("conventional", "XGBoost"), ("conventional", "LR"),
                        ("microstate+conventional", "XGBoost")]:
        r = run_cv(mname, base)
        comp[f"{mname} [{base}]"] = {**metrics(y, r["oof"]), "fold_auc_sd": float(np.std(r["fold_auc"]))}
        oofs[f"{mname} [{base}]"] = r["oof"]
        print(f"  {mname} [{base}]: AUC={comp[f'{mname} [{base}]']['auc']:.3f}")
    R["model_comparison"] = comp

    # ---------------- 2. cumulative ablation (XGBoost), same order as the base paper
    print("2. ablation")
    abl = {}
    steps = ["temporal", "temporal+transition", "temporal+transition+complexity",
             "temporal+transition+complexity+state_spectral"]
    for s in steps:
        r = run_cv("XGBoost", s)
        abl[s] = {**metrics(y, r["oof"]), "fold_auc_sd": float(np.std(r["fold_auc"])),
                  "n_features": design(0, s).shape[1]}
        print(f"  {s}: AUC={abl[s]['auc']:.3f}")
    R["ablation"] = abl

    # ---------------- 3. SHAP top-20 retraining, selection inside each training fold
    print("3. in-fold SHAP top-20")
    r = run_cv("XGBoost", "microstate", top_k=20)
    R["shap_top20_infold"] = metrics(y, r["oof"])
    print(f"  AUC={R['shap_top20_infold']['auc']:.3f}")

    # ---------------- 4. permutation test for the best microstate model
    best = max(models(), key=lambda m: comp[m]["auc"])
    print(f"4. permutation test ({N_PERM}x, {best}, default hyper-parameters)")
    true_auc = roc_auc_score(y, run_cv(best, "microstate", tune=False)["oof"])
    rng = np.random.default_rng(C.SEED)
    null = []
    for i in range(N_PERM):
        yp = pd.Series(rng.permutation(y.values), index=y.index)
        null.append(roc_auc_score(yp, run_cv(best, "microstate", tune=False, y_override=yp)["oof"]))
    R["permutation"] = {"model": best, "auc_untuned": true_auc, "n_perm": N_PERM,
                        "p_value": (1 + sum(n >= true_auc for n in null)) / (N_PERM + 1),
                        "null_mean": float(np.mean(null)), "null_95pct": float(np.percentile(null, 95))}
    print("  ", R["permutation"])

    # ---------------- 5. group statistics on every microstate feature (subject level, FDR)
    print("5. statistics")
    allf = fold_features("all").loc[y.index]
    msf = allf[columns(allf, list(M.FEATURE_GROUPS))]
    rows = []
    for c in msf.columns:
        a, t = msf.loc[y == 1, c], msf.loc[y == 0, c]
        u = stats.mannwhitneyu(a, t)
        sp = np.sqrt(((len(a) - 1) * a.var() + (len(t) - 1) * t.var()) / (len(a) + len(t) - 2))
        rows.append({"feature": c, "ASD_median": a.median(), "TD_median": t.median(), "p": u.pvalue,
                     "cohens_d": (a.mean() - t.mean()) / sp if sp else 0, "cliffs_delta": cliffs_delta(a, t)})
    st = pd.DataFrame(rows)
    st["p_fdr"] = multipletests(st["p"], method="fdr_bh")[1]
    st = st.sort_values("p")
    st.to_csv(REP / "feature_statistics.csv", index=False)
    R["n_features_p05_uncorrected"] = int((st["p"] < 0.05).sum())
    R["n_features_fdr05"] = int((st["p_fdr"] < 0.05).sum())
    R["top_features_stats"] = st.head(10).round(4).to_dict("records")

    # ---------------- 6. final model on all ASD+TD -> siblings, SRS-2 association
    print("6. final model + siblings")
    est, grid = models()["XGBoost"]
    Xall = design("all", "microstate")
    final = GridSearchCV(est, grid, cv=INNER, scoring="roc_auc").fit(Xall.loc[y.index], y.values).best_estimator_
    sib = SP["siblings_heldout"]
    p_sib = pd.Series(final.predict_proba(Xall.loc[sib])[:, 1], index=sib)
    R["siblings"] = {"n": len(sib), "mean_p_asd": float(p_sib.mean()),
                     "oof_mean_p_asd_ASD": float(oofs["XGBoost"][y == 1].mean()),
                     "oof_mean_p_asd_TD": float(oofs["XGBoost"][y == 0].mean())}
    srs = PARTS.loc[y.index, "srs2_total_t"]
    ok = srs.notna()
    rho = stats.spearmanr(oofs["XGBoost"][ok], srs[ok])
    R["srs2_vs_oof_probability"] = {"n": int(ok.sum()), "spearman_rho": float(rho.statistic), "p": float(rho.pvalue)}
    joblib.dump({"model": final, "features": list(Xall.columns), "templates": np.load(FEAT / "templates_all.npy"),
                 "ch_names": list(np.load(FEAT / "ch_names.npy")), "cv_auc": comp["XGBoost"]["auc"],
                 "train_feature_frame": Xall.loc[y.index]}, MODELS / "final_model.joblib")

    # ---------------- figures
    print("7. figures")
    info = mne.create_info(list(np.load(FEAT / "ch_names.npy")), 256, "eeg")
    info.set_montage("biosemi64")
    tm = np.load(FEAT / "templates_all.npy")
    fig, ax = plt.subplots(1, 4, figsize=(7, 1.9))
    for k in range(4):
        mne.viz.plot_topomap(tm[k], info, axes=ax[k], show=False, contours=4, cmap="RdBu_r")
        ax[k].set_title(M.STATES[k])
    fig.savefig(FIG / "fig_microstate_maps.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for name in list(models()) + ["LR [sex_only]", "XGBoost [conventional]"]:
        fpr, tpr, _ = roc_curve(y, oofs[name])
        ax.plot(fpr, tpr, lw=1.2, ls="--" if "[" in name else "-", label=f"{name} ({comp[name]['auc']:.2f})")
    ax.plot([0, 1], [0, 1], c="grey", lw=0.6)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=6)
    fig.savefig(FIG / "fig_roc.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    lab = ["T", "T+Tr", "T+Tr+Cx", "All"]
    vals = [abl[s]["auc"] for s in steps]
    ax.bar(lab, vals, color=sns.color_palette("deep", 4))
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, c="grey", lw=0.6, ls="--"); ax.set_ylim(0.3, 1); ax.set_ylabel("AUC (subject-wise CV)")
    fig.savefig(FIG / "fig_ablation.png"); plt.close(fig)

    plt.figure(figsize=(3.4, 4))
    shap.summary_plot(shap_oof.values, design(0, "microstate").loc[shap_oof.index], plot_type="bar",
                      max_display=15, show=False, plot_size=None)
    plt.xlabel("mean |SHAP| (test children only)"); plt.savefig(FIG / "fig_shap_bar.png"); plt.close()
    plt.figure(figsize=(3.6, 4))
    shap.summary_plot(shap_oof.values, design(0, "microstate").loc[shap_oof.index], max_display=15,
                      show=False, plot_size=None)
    plt.savefig(FIG / "fig_shap_beeswarm.png"); plt.close()

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    d = pd.DataFrame({"P(ASD)": pd.concat([oofs["XGBoost"][y == 0], oofs["XGBoost"][y == 1], p_sib]),
                      "group": ["TD"] * int((y == 0).sum()) + ["ASD"] * int(y.sum()) + ["Sibling"] * len(sib)})
    sns.boxplot(d, x="group", y="P(ASD)", ax=ax, palette="deep", width=0.5, fliersize=0)
    sns.stripplot(d, x="group", y="P(ASD)", ax=ax, color="k", size=2)
    fig.savefig(FIG / "fig_siblings.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    cm = confusion_matrix(y, (oofs["XGBoost"] >= 0.5).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["TD", "ASD"], yticklabels=["TD", "ASD"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.savefig(FIG / "fig_confusion.png"); plt.close(fig)

    top6 = st.head(6)["feature"].tolist()
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.8))
    for ax, c in zip(axs.ravel(), top6):
        dd = pd.DataFrame({"v": msf[c], "g": np.where(y == 1, "ASD", "TD")})
        sns.violinplot(dd, x="g", y="v", ax=ax, palette="deep", inner="quartile", cut=0)
        pf = st.set_index("feature").loc[c, "p_fdr"]
        ax.set_title(f"{c}\nq={pf:.3f}", fontsize=7); ax.set_xlabel(""); ax.set_ylabel("")
    fig.tight_layout(); fig.savefig(FIG / "fig_top_features.png"); plt.close(fig)

    # ---------------- save
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return float(o) if isinstance(o, (np.floating, np.integer)) else o
    (REP / "results.json").write_text(json.dumps(clean(R), indent=2))
    o = pd.DataFrame(oofs)
    o.insert(0, "label", y)
    o.to_csv(REP / "oof_predictions.csv", index_label="participant_id")
    p_sib.rename("XGBoost_final").to_csv(REP / "sibling_predictions.csv", index_label="participant_id")
    shap_oof.to_csv(REP / "shap_oof_xgboost.csv", index_label="participant_id")
    md = ["# Results (participant-level 5-fold CV, ASD n=%d vs TD n=%d)\n" % (y.sum(), (1 - y).sum()),
          "## Model comparison\n", pd.DataFrame(comp).T.round(3).to_markdown(),
          "\n## Cumulative ablation (XGBoost)\n", pd.DataFrame(abl).T.round(3).to_markdown(),
          "\n## In-fold SHAP top-20 retraining\n", pd.Series(R["shap_top20_infold"]).round(3).to_markdown(),
          "\n## Permutation test\n", json.dumps(clean(R["permutation"]), indent=1),
          f"\n## Statistics\nfeatures p<0.05 uncorrected: {R['n_features_p05_uncorrected']}, after FDR: {R['n_features_fdr05']}\n",
          st.head(10).round(4).to_markdown(index=False),
          "\n## Siblings / SRS-2\n", json.dumps(clean(R["siblings"]), indent=1), json.dumps(clean(R["srs2_vs_oof_probability"]), indent=1)]
    (REP / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
