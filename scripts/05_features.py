"""Microstate templates + subject-level features, leakage-free.

For each CV fold, templates are learned ONLY from that fold's training children, then
used to compute features for everyone (train, test, siblings). An extra 'all' template
set (all ASD+TD children) is used for the final deployed model / UI and for naming.

Outputs (data/derivatives/features/):
  templates_all.npy, templates_fold{k}.npy
  features_fold{k}.csv, features_all.csv, conventional.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg import microstates as M  # noqa: E402

OUT = C.DERIV / "features"
PEAKS_PER_CHILD = 1500


def peaks_for(sub, seed):
    x, info = M.load_subject(sub)
    return M.gfp_peaks(M.ms_band(x, info["sfreq"]), PEAKS_PER_CHILD, np.random.default_rng(seed))


def feats_for(sub, maps):
    x, info = M.load_subject(sub)
    return {"participant_id": sub, **M.subject_features(x, info, maps)}


def conv_for(sub):
    x, info = M.load_subject(sub)
    return {"participant_id": sub, **M.conventional_features(x, info)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = json.loads(C.SPLITS.read_text())
    main_ids = list(sp["labels"])
    everyone = main_ids + sp["siblings_heldout"]
    info = M.load_subject(main_ids[0])[1]
    np.save(OUT / "ch_names.npy", np.array(info.ch_names))

    print("extracting GFP peaks ...")
    peaks = dict(zip(main_ids, Parallel(n_jobs=8)(delayed(peaks_for)(s, i) for i, s in enumerate(main_ids))))

    # reference template set: all ASD+TD children, ordered by explained variance
    ref, gev = M.modified_kmeans(np.concatenate([peaks[s] for s in main_ids]))
    expl = [(np.abs(np.concatenate(list(peaks.values())) @ m) ** 2).sum() for m in ref]
    ref = ref[np.argsort(expl)[::-1]]
    np.save(OUT / "templates_all.npy", ref)
    print(f"all-children templates: GEV={gev:.3f}")

    print("conventional (non-microstate) band-power features ...")
    pd.DataFrame(Parallel(n_jobs=8)(delayed(conv_for)(s) for s in everyone)).to_csv(OUT / "conventional.csv", index=False)

    sets = [("all", ref)]
    for f in sp["folds"]:
        tr = f["train"]
        maps, g = M.modified_kmeans(np.concatenate([peaks[s] for s in tr]))
        maps = M.order_templates(maps, ref)
        sim = np.abs((maps * ref).sum(1))
        print(f"fold {f['fold']}: GEV={g:.3f}, |corr| with reference maps={np.round(sim, 3)}")
        np.save(OUT / f"templates_fold{f['fold']}.npy", maps)
        sets.append((f"fold{f['fold']}", maps))

    for name, maps in sets:
        rows = Parallel(n_jobs=8)(delayed(feats_for)(s, maps) for s in everyone)
        pd.DataFrame(rows).to_csv(OUT / f"features_{name}.csv", index=False)
        print("wrote", OUT / f"features_{name}.csv")


if __name__ == "__main__":
    main()
