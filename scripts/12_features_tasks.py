"""Microstate + band-power features for each task paradigm, leakage-free.

Same rule as 05_features.py: for every CV fold and every task, the 4 microstate templates are
learned ONLY from that fold's training children who have clean data for that task. An 'all' set
(all ASD+TD children) is used for the group statistics. Task templates are put in the same
MS1-MS4 order as the resting-state reference maps so the names match across paradigms.

Outputs (data/derivatives/features_tasks/):
  <task>_fold{k}.csv, <task>_all.csv, <task>_conventional.csv, <task>_templates_*.npy
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg import microstates as M  # noqa: E402

CLEAN_T = C.DERIV / "clean_tasks"
OUT = C.DERIV / "features_tasks"
TASKS = ("ASSR", "AVSRT", "Beepflash", "FAST", "IC")
PEAKS_PER_CHILD = 1500
REST_REF = np.load(C.DERIV / "features" / "templates_all.npy")
CH = list(np.load(C.DERIV / "features" / "ch_names.npy"))


def load(sub, task):
    ep = mne.read_epochs(CLEAN_T / f"{sub}_task-{task}_clean-epo.fif", preload=True, verbose="ERROR")
    ep.pick(CH)                                         # same channel order as the resting data
    ep.set_eeg_reference("average", verbose="ERROR")
    return ep.get_data().astype(np.float32), ep.info


def peaks_for(sub, task, seed):
    x, info = load(sub, task)
    return M.gfp_peaks(M.ms_band(x, info["sfreq"]), PEAKS_PER_CHILD, np.random.default_rng(seed))


def feats_for(sub, task, maps):
    x, info = load(sub, task)
    return {"participant_id": sub, "clean_seconds": x.shape[0] * C.EPOCH_LEN, **M.subject_features(x, info, maps)}


def conv_for(sub, task):
    x, info = load(sub, task)
    return {"participant_id": sub, **M.conventional_features(x, info)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = json.loads(C.SPLITS.read_text())
    main_ids = list(sp["labels"])
    everyone = main_ids + sp["siblings_heldout"]
    summary = {}
    for task in TASKS:
        have = [s for s in everyone if (CLEAN_T / f"{s}_task-{task}_clean-epo.fif").exists()]
        have_main = [s for s in main_ids if s in have]
        print(f"\n== {task}: {len(have_main)} ASD/TD children + {len(have) - len(have_main)} siblings with clean data")
        peaks = dict(zip(have_main, Parallel(n_jobs=14)(delayed(peaks_for)(s, task, i)
                                                        for i, s in enumerate(have_main))))
        ref, gev = M.modified_kmeans(np.concatenate(list(peaks.values())))
        ref = M.order_templates(ref, REST_REF)
        np.save(OUT / f"{task}_templates_all.npy", ref)
        sim = np.abs((ref * REST_REF).sum(1))
        summary[task] = {"n_main": len(have_main), "n_siblings": len(have) - len(have_main),
                         "gev_all": float(gev), "corr_with_rest_maps": np.round(sim, 3).tolist()}
        print(f"  all-children GEV={gev:.3f}; |corr| with resting maps={np.round(sim, 3)}")

        pd.DataFrame(Parallel(n_jobs=14)(delayed(conv_for)(s, task) for s in have)).to_csv(
            OUT / f"{task}_conventional.csv", index=False)
        sets = [("all", ref)]
        for f in sp["folds"]:
            tr = [s for s in f["train"] if s in peaks]
            maps, g = M.modified_kmeans(np.concatenate([peaks[s] for s in tr]))
            maps = M.order_templates(maps, ref)
            np.save(OUT / f"{task}_templates_fold{f['fold']}.npy", maps)
            sets.append((f"fold{f['fold']}", maps))
            print(f"  fold {f['fold']}: GEV={g:.3f}")
        for name, maps in sets:
            rows = Parallel(n_jobs=14)(delayed(feats_for)(s, task, maps) for s in have)
            pd.DataFrame(rows).to_csv(OUT / f"{task}_{name}.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
