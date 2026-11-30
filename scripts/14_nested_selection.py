"""Honest accuracy for 'pick the best paradigm + model, then use it'.

13_train_tasks.py tried 36 single-paradigm configurations and the best (AVSRT, XGBoost) was chosen
after looking at the test folds, which flatters it. Here the choice is made INSIDE each outer
training fold: every configuration is scored by inner 3-fold CV on the training children only,
the winner is tuned and fitted on those children, and only then scored on the untouched test children.
Test children without the chosen paradigm get the resting-state RF prediction (every child has rest).

Note: the in-fold microstate templates of each outer fold are learned from all of that fold's
training children (no labels are used to make them), so the inner validation children shared them.

Output: reports/nested_selection.json
"""
import importlib.util
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t13", ROOT / "scripts" / "13_train_tasks.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
warnings.filterwarnings("ignore")
y, T = m.y, m.T
CONFIGS = [(t, n, c) for t in m.TASKS for n in m.MODEL_NAMES for c in (False, True)]


def inner_score(X, ids, task, name, conv):
    ids = [s for s in ids if s in X.index]
    yy = y.loc[ids]
    oof = pd.Series(np.nan, index=ids)
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=m.C.SEED).split(ids, yy):
        tr_ids, va_ids = [ids[i] for i in tr], [ids[i] for i in va]
        oof.loc[va_ids] = m.fit_predict(name, X.loc[tr_ids], yy.loc[tr_ids].values, X.loc[va_ids], tune=False)
    return roc_auc_score(yy, oof)


def main():
    oof = pd.Series(np.nan, index=y.index)
    chosen, fallback = [], 0
    for f in T.SP["folds"]:
        frames = {(t, c): m.task_frame(t, f["fold"], c) for t in m.TASKS for c in (False, True)}
        scores = {(t, n, c): inner_score(frames[(t, c)], f["train"], t, n, c) for t, n, c in CONFIGS}
        t, n, c = max(scores, key=scores.get)
        chosen.append(f"{t}|{n}|{'ms+bp' if c else 'ms'}")
        X = frames[(t, c)]
        tr = [s for s in f["train"] if s in X.index]
        te = [s for s in f["test"] if s in X.index]
        oof.loc[te] = m.fit_predict(n, X.loc[tr], y.loc[tr].values, X.loc[te], tune=True)
        rest_te = [s for s in f["test"] if s not in X.index]
        if rest_te:
            fallback += len(rest_te)
            Xr = frames[("Rest", False)]
            oof.loc[rest_te] = m.fit_predict("RF", Xr.loc[f["train"]], y.loc[f["train"]].values, Xr.loc[rest_te], True)
        print(f"fold {f['fold']}: chose {chosen[-1]} (inner AUC {scores[(t, n, c)]:.3f}); "
              f"test AUC {roc_auc_score(y.loc[f['test']], oof.loc[f['test']]):.3f}", flush=True)
    R = {**T.metrics(y, oof), "n": len(y), "chosen_per_fold": chosen, "choice_counts": dict(Counter(chosen)),
         "test_children_on_rest_fallback": fallback}
    R = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in R.items()}
    print(json.dumps(R, indent=1))
    (T.REP / "nested_selection.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
