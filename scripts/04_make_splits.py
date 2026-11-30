"""Participant-level cross-validation folds shared by all three papers (protocol step 3).

* ASD vs TD only. A child's epochs never appear in both train and test.
* Folds are stratified by group x sex so every fold has the same sex mix.
* Siblings are NOT in the folds: no family IDs exist, so they are kept as a separate
  held-out set (e.g. 'does the model place siblings between ASD and TD?').
* Every paper must load these exact folds so results are comparable.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402


def main():
    df = pd.read_csv(C.QC / "qc_summary.csv")
    df = df[df["included"]]
    main_set = df[df["group"].isin(["ASD", "TD"])].reset_index(drop=True)
    strata = main_set["group"] + "_" + main_set["sex"].fillna("u")
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    folds = []
    for k, (tr, te) in enumerate(skf.split(main_set, strata)):
        folds.append({"fold": k,
                      "train": main_set.loc[tr, "participant_id"].tolist(),
                      "test": main_set.loc[te, "participant_id"].tolist()})
        tr_ids, te_ids = set(folds[-1]["train"]), set(folds[-1]["test"])
        assert not tr_ids & te_ids, "participant leakage!"

    out = {
        "seed": C.SEED,
        "labels": dict(zip(main_set["participant_id"], (main_set["group"] == "ASD").astype(int))),
        "folds": folds,
        "siblings_heldout": df.loc[df["group"] == "ASD SIBLING", "participant_id"].tolist(),
    }
    C.SPLITS.write_text(json.dumps(out, indent=2))
    for f in folds:
        te = main_set[main_set.participant_id.isin(f["test"])]
        print(f"fold {f['fold']}: train {len(f['train'])}, test {len(f['test'])} "
              f"(ASD {sum(te.group == 'ASD')}, TD {sum(te.group == 'TD')}, female {sum(te.sex == 'f')})")
    print(f"siblings held out: {len(out['siblings_heldout'])}")
    print("wrote", C.SPLITS)


if __name__ == "__main__":
    main()
