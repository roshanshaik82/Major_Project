"""Does combining paradigms help? Resting state + five task paradigms, same folds and protocol as 06_train.py.

Compared, all with participant-level 5-fold CV (same folds), in-fold templates and nested GridSearchCV:
  * each paradigm alone (children with clean data for it)
  * early fusion: all paradigms' microstate features in one model (missing paradigm -> median, imputed in-fold)
  * late fusion: one model per paradigm, test-child probability = mean over the paradigms that child has
  * the same two fusions with band-power features added
Then a 200-run label-permutation test for the best fused configuration (default hyper-parameters).

Outputs: reports/tasks_results.json, reports/tasks_results.md, reports/figures/tasks_auc.png
"""
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train", ROOT / "scripts" / "06_train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)                      # reuse models(), metrics(), folds, labels, sex
C, M = T.C, T.M
warnings.filterwarnings("ignore")

FT = C.DERIV / "features_tasks"
TASKS = ("Rest", "ASSR", "AVSRT", "Beepflash", "FAST", "IC")
MODEL_NAMES = ("LR", "RF", "XGBoost")
y = T.LABELS
N_PERM = 200


def model(name):
    """Same estimator + grid as 06_train.py, with an in-fold median imputer in front."""
    est, grid = T.models()[name]
    if isinstance(est, Pipeline):
        return make_pipeline(SimpleImputer(strategy="median"), *[s for _, s in est.steps]), grid
    step = type(est).__name__.lower()
    return make_pipeline(SimpleImputer(strategy="median"), est), {f"{step}__{k}": v for k, v in grid.items()}


def task_frame(task, fold, conv=False):
    if task == "Rest":
        ms = T.fold_features(fold)
        ms = ms[T.columns(ms, list(M.FEATURE_GROUPS))]
        df = ms.join(T.CONV) if conv else ms
    else:
        ms = pd.read_csv(FT / f"{task}_{fold if fold == 'all' else f'fold{fold}'}.csv").set_index("participant_id")
        ms = ms[T.columns(ms, list(M.FEATURE_GROUPS))]
        df = ms.join(pd.read_csv(FT / f"{task}_conventional.csv").set_index("participant_id")) if conv else ms
    return df.add_prefix(f"{task}__")


def fit_predict(name, Xtr, ytr, Xte, tune):
    est, grid = model(name)
    m = GridSearchCV(est, grid, cv=T.INNER, scoring="roc_auc", n_jobs=1).fit(Xtr, ytr).best_estimator_ \
        if tune else clone(est).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def cv_single(name, task, conv=False, tune=True, yy=None):
    yy = y if yy is None else yy
    oof = pd.Series(np.nan, index=y.index)
    for f in T.SP["folds"]:
        X = task_frame(task, f["fold"], conv)
        tr = [s for s in f["train"] if s in X.index]
        te = [s for s in f["test"] if s in X.index]
        oof.loc[te] = fit_predict(name, X.loc[tr], yy.loc[tr].values, X.loc[te], tune)
    return oof


def cv_early(name, conv=False, tune=True, yy=None):
    yy = y if yy is None else yy
    oof = pd.Series(np.nan, index=y.index)
    for f in T.SP["folds"]:
        X = pd.concat([task_frame(t, f["fold"], conv) for t in TASKS], axis=1).reindex(y.index)
        oof.loc[f["test"]] = fit_predict(name, X.loc[f["train"]], yy.loc[f["train"]].values, X.loc[f["test"]], tune)
    return oof


def late_from(singles):
    return pd.concat(singles, axis=1).mean(axis=1)      # mean over the paradigms each child has


def score(oof):
    ok = oof.notna()
    return {**T.metrics(y[ok], oof[ok]), "n": int(ok.sum())}


def main():
    R = {"tasks": TASKS, "n_with_task": {}, "single": {}, "fusion": {}}
    singles = {}
    for task in TASKS:
        n = int(task_frame(task, "all").reindex(y.index).notna().all(axis=1).sum())
        R["n_with_task"][task] = n
        for name in MODEL_NAMES:
            for conv in (False, True):
                key = f"{name}|{task}|{'ms+bp' if conv else 'ms'}"
                singles[key] = cv_single(name, task, conv)
                R["single"][key] = score(singles[key])
                print(f"{key:28s} n={R['single'][key]['n']:3d} AUC={R['single'][key]['auc']:.3f} "
                      f"acc={R['single'][key]['accuracy']:.3f}", flush=True)
    for name in MODEL_NAMES:
        for conv, tag in ((False, "ms"), (True, "ms+bp")):
            e = cv_early(name, conv)
            R["fusion"][f"{name}|early|{tag}"] = score(e)
            lf = late_from([singles[f"{name}|{t}|{tag}"] for t in TASKS])
            R["fusion"][f"{name}|late|{tag}"] = score(lf)
            for k in (f"{name}|early|{tag}", f"{name}|late|{tag}"):
                print(f"{k:28s} AUC={R['fusion'][k]['auc']:.3f} acc={R['fusion'][k]['accuracy']:.3f}", flush=True)
    sex = T.run_cv("LR", "sex_only")["oof"]
    R["sex_only"] = score(sex)

    # permutation test for the best fused configuration, default hyper-parameters (as in 06_train.py)
    best = max(R["fusion"], key=lambda k: R["fusion"][k]["auc"])
    name, kind, tag = best.split("|")
    conv = tag == "ms+bp"

    def run(yy):
        if kind == "early":
            return cv_early(name, conv, tune=False, yy=yy)
        return late_from([cv_single(name, t, conv, tune=False, yy=yy) for t in TASKS])

    observed = roc_auc_score(y, run(y))
    rng = np.random.default_rng(C.SEED)
    null = []
    for i in range(N_PERM):
        yp = pd.Series(rng.permutation(y.values), index=y.index)
        null.append(roc_auc_score(yp, run(yp)))
        if (i + 1) % 20 == 0:
            print(f"  permutation {i + 1}/{N_PERM}", flush=True)
    R["permutation"] = {"config": best, "auc_untuned": float(observed), "n_perm": N_PERM,
                        "p_value": (1 + sum(n >= observed for n in null)) / (N_PERM + 1),
                        "null_mean": float(np.mean(null)), "null_95pct": float(np.percentile(null, 95))}
    print(R["permutation"])
    (T.REP / "tasks_results.json").write_text(json.dumps(R, indent=1))

    cols = ["n", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auc"]
    single = pd.DataFrame(R["single"]).T[cols].astype(float).round(3)
    fusion = pd.DataFrame(R["fusion"]).T[cols].astype(float).round(3)
    with open(T.REP / "tasks_results.md", "w") as fh:
        fh.write("# Combining SFARI paradigms (participant-level 5-fold CV, same folds as the main study)\n\n")
        fh.write("ms = microstate features, ms+bp = microstate + band-power features. "
                 "Each task file is the first 180 s of run 1.\n\n## Each paradigm alone\n\n")
        fh.write(single.to_markdown() + "\n\n## Fusion (all 97 children)\n\n" + fusion.to_markdown())
        fh.write(f"\n\nSex-only baseline: AUC {R['sex_only']['auc']:.3f}, accuracy {R['sex_only']['accuracy']:.3f}\n\n")
        fh.write("## Permutation test\n\n" + json.dumps(R["permutation"], indent=1) + "\n")

    fig, ax = plt.subplots(figsize=(7, 2.8))
    best_single = [max(R["single"][f"{m}|{t}|{c}"]["auc"] for m in MODEL_NAMES for c in ("ms", "ms+bp"))
                   for t in TASKS]
    labels = list(TASKS) + ["Early fusion", "Late fusion"]
    vals = best_single + [max(R["fusion"][f"{m}|{k}|{c}"]["auc"] for m in MODEL_NAMES for c in ("ms", "ms+bp"))
                          for k in ("early", "late")]
    ax.bar(labels, vals, color=["#7A8794"] * len(TASKS) + ["#0E6B73"] * 2)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.axhline(R["sex_only"]["auc"], color="#A23B52", lw=0.8, ls="--", label=f"sex only ({R['sex_only']['auc']:.2f})")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0.3, 0.85)
    ax.set_ylabel("Best AUC (participant-level CV)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(T.FIG / "tasks_auc.png")
    print("wrote reports/tasks_results.md")


if __name__ == "__main__":
    main()
