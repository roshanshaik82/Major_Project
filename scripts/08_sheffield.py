"""Replication on the base paper's own dataset: Sheffield adults (Milne/Dickinson, ORDA 16840351).

28 ASD + 28 controls, 18-68 y, eyes-closed rest, ~160 s, 512 Hz, UK mains (50 Hz).
Channel sets differ per file (47-63 channels); 9 files (all controls) use BioSemi-128 labels.
Every file is cleaned with the shared protocol in its native layout, then projected onto one
common BioSemi-64 grid by spherical-spline interpolation (instead of zero-filling).

Evaluations:
  * subject-wise 5-fold CV, microstate templates fit inside each training fold
  * 'cap type only' baseline (128- vs 64-label cap) -> size of the layout confound
  * epoch-wise vs subject-wise 10-fold CV with per-epoch features (base-paper protocol)
Outputs: reports/sheffield.json, reports/figures/fig_sheffield.png
"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg import microstates as M  # noqa: E402
from asd_eeg.preprocessing import clean_raw  # noqa: E402

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
RAW = C.DATA / "raw" / "sheffield"
OUT = C.DERIV / "sheffield"
REP = C.ROOT / "reports"
B64 = mne.channels.make_standard_montage("biosemi64")
B128 = mne.channels.make_standard_montage("biosemi128")
_spec = importlib.util.spec_from_file_location("leak", Path(__file__).with_name("07_leakage_demo.py"))
leak = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(leak)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300, "savefig.bbox": "tight"})


def meta(n: int) -> dict:
    setname = str(scipy.io.loadmat(RAW / f"{n}Abby_Resting.set", squeeze_me=True,
                                   struct_as_record=False)["EEG"].setname)
    return {"sid": f"shef-{n:02d}", "file": n, "setname": setname, "asd": int(setname.startswith("ASD"))}


def clean_one(n: int) -> dict:
    m = meta(n)
    raw = mne.io.read_raw_eeglab(RAW / f"{n}Abby_Resting.set", preload=True)
    n1020 = sum(c in B64.ch_names for c in raw.ch_names)
    m["cap"] = "biosemi128" if n1020 <= 3 else "biosemi64"
    m["n_channels_recorded"] = len(raw.ch_names)
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    raw.set_montage(B128 if m["cap"] == "biosemi128" else B64, on_missing="ignore")
    raw.pick([c for c in raw.ch_names if not np.isnan(raw.info["chs"][raw.ch_names.index(c)]["loc"][0])])
    epochs, qc = clean_raw(raw, {"status": "ok"}, line_freq=50.0)
    m.update({k: qc.get(k) for k in ("status", "clean_seconds", "bad_channel_frac")})
    m["n_bad_channels"] = len(qc.get("bad_channels", []))
    m["n_ica_removed"] = len(qc.get("ica_removed", {}))
    if epochs is not None:
        epochs = epochs.interpolate_to(B64, method="spline")   # common 64-electrode grid
        epochs.set_eeg_reference("average")
        epochs.save(OUT / f"{m['sid']}-epo.fif", overwrite=True)
    return m


def load(sid):
    ep = mne.read_epochs(OUT / f"{sid}-epo.fif", preload=True)
    return ep.get_data().astype(np.float32), ep.info


def peaks(sid, seed):
    x, info = load(sid)
    return M.gfp_peaks(M.ms_band(x, info["sfreq"]), 1500, np.random.default_rng(seed))


def feats(sid, maps):
    x, info = load(sid)
    return {"sid": sid, **M.subject_features(x, info, maps)}


def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, yhat), "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "f1": f1_score(y, yhat),
            "auc": roc_auc_score(y, p)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("cleaning 56 recordings ...")
    info = pd.DataFrame(Parallel(n_jobs=6)(delayed(clean_one)(n) for n in range(1, 57)))
    info.to_csv(OUT / "sheffield_qc.csv", index=False)
    print(info.groupby(["asd", "cap"]).size())
    print(info["status"].value_counts())
    inc = info[info["status"] == "ok"].reset_index(drop=True)
    y = inc["asd"].values
    ids = inc["sid"].tolist()
    R = {"n_included": {"ASD": int(y.sum()), "control": int((1 - y).sum())},
         "cap_by_group": {f"asd={a},{c}": int(n) for (a, c), n in inc.groupby(["asd", "cap"]).size().items()},
         "clean_seconds_median": float(inc["clean_seconds"].median())}

    # ---------- subject-wise CV with in-fold templates
    print("peaks ...")
    pk = dict(zip(ids, Parallel(n_jobs=8)(delayed(peaks)(s, i) for i, s in enumerate(ids))))
    ref, _ = M.modified_kmeans(np.concatenate(list(pk.values())))
    skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    est = {
        "LR": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), {"logisticregression__C": [0.01, 0.1, 1]}),
        "RF": (RandomForestClassifier(n_estimators=500, random_state=C.SEED, n_jobs=4), {"max_depth": [3, None], "min_samples_leaf": [1, 5]}),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                  random_state=C.SEED, n_jobs=4, eval_metric="logloss"),
                    {"max_depth": [2, 3], "min_child_weight": [1, 5]}),
    }
    oof = {k: np.zeros(len(ids)) for k in list(est) + ["cap_only"]}
    cap = (inc["cap"] == "biosemi128").astype(float).values.reshape(-1, 1)
    for k, (tr, te) in enumerate(skf.split(ids, y)):
        maps, _ = M.modified_kmeans(np.concatenate([pk[ids[i]] for i in tr]))
        maps = M.order_templates(maps, ref)
        F = pd.DataFrame(Parallel(n_jobs=8)(delayed(feats)(ids[i], maps) for i in range(len(ids)))).set_index("sid")
        X = F.values
        for name, (e, grid) in est.items():
            inner = StratifiedKFold(3, shuffle=True, random_state=C.SEED)
            mdl = GridSearchCV(clone(e), grid, cv=inner, scoring="roc_auc").fit(X[tr], y[tr]).best_estimator_
            oof[name][te] = mdl.predict_proba(X[te])[:, 1]
        oof["cap_only"][te] = LogisticRegression().fit(cap[tr], y[tr]).predict_proba(cap[te])[:, 1]
        print(f"fold {k} done")
    R["subject_wise_cv"] = {k: metrics(y, v) for k, v in oof.items()}
    for k, v in R["subject_wise_cv"].items():
        print(k, {a: round(b, 3) for a, b in v.items()})

    # ---------- base-paper protocol: per-epoch features, epoch-wise vs subject-wise 10-fold
    print("epoch-level features ...")
    rows = sum(Parallel(n_jobs=8, prefer="threads")(delayed(lambda s: leak.epoch_rows_from(*load(s), ref, s))(s) for s in ids), [])
    df = pd.DataFrame(rows)
    lab = dict(zip(ids, y))
    ye = df["participant_id"].map(lab).values
    g = df["participant_id"].values
    Xe = df.drop(columns="participant_id").values
    pe = leak.cv_auc(Xe, ye, StratifiedKFold(10, shuffle=True, random_state=C.SEED))
    ps = leak.cv_auc(Xe, ye, StratifiedGroupKFold(10, shuffle=True, random_state=C.SEED), g)
    R["epoch_protocol"] = {"n_epochs": len(df)}
    for name, p in [("epoch_wise", pe), ("subject_wise", ps)]:
        child = pd.DataFrame({"g": g, "p": p, "y": ye}).groupby("g").mean()
        R["epoch_protocol"][name] = {"epoch_accuracy": accuracy_score(ye, p >= 0.5), "epoch_auc": roc_auc_score(ye, p),
                                     "child_accuracy": accuracy_score(child["y"], child["p"] >= 0.5),
                                     "child_auc": roc_auc_score(child["y"], child["p"])}
        print(name, {a: round(b, 3) for a, b in R["epoch_protocol"][name].items()})
    (REP / "sheffield.json").write_text(json.dumps(R, indent=2, default=float))

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))
    from make_sheffield_fig import make
    make(R)


if __name__ == "__main__":
    main()
