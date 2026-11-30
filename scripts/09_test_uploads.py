"""Run outside recordings (never used to train the model) through the same path as the UI upload.

Copies sample files into data/outside/ so they can also be uploaded by hand in the UI:
  * Sheffield adults (EEGLAB .set + .fdt, 50 Hz mains): one autistic and one control on the BioSemi-64 cap,
    one control on the BioSemi-128 cap
  * PhysioNet EEGBCI subject 1, runs 1-2 (EDF, 64 ch at 160 Hz, 1-min eyes-open / eyes-closed baseline)
Writes reports/outside_test.csv.
"""
import shutil
import sys
import time
from pathlib import Path

import joblib
import mne
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asd_eeg import microstates as M  # noqa: E402
from asd_eeg.preprocessing import load_any, prepare_upload  # noqa: E402

OUT = ROOT / "data" / "outside"
OUT.mkdir(parents=True, exist_ok=True)
SHEF = ROOT / "data" / "raw" / "sheffield"


def shef_group(set_file):
    name = str(loadmat(set_file, squeeze_me=True, struct_as_record=False)["EEG"].setname)
    return "autistic adult" if name.startswith("ASD") else "control adult"


def pick_sheffield():
    want = {"autistic adult|biosemi64": None, "control adult|biosemi64": None, "control adult|biosemi128": None}
    for f in sorted(SHEF.glob("*.set")):
        cap = load_any(f).info["description"]
        key = f"{shef_group(f)}|{cap}"
        if key in want and want[key] is None:
            want[key] = f
        if all(want.values()):
            break
    files = []
    for key, f in want.items():
        for ext in (".set", ".fdt"):
            shutil.copy(f.with_suffix(ext), OUT / f"sheffield_{f.stem}{ext}")
        files.append((OUT / f"sheffield_{f.stem}.set", key.split("|")[0], 50))
    return files


def pick_eegbci():
    paths = mne.datasets.eegbci.load_data(1, [1, 2], path=str(ROOT / "data" / "mne_data"), update_path=False)
    files = []
    for p, cond in zip(paths, ["eyes open", "eyes closed"]):
        dst = OUT / f"eegbci_S001_{cond.replace(' ', '_')}.edf"
        shutil.copy(p, dst)
        files.append((dst, f"adult, {cond} (no diagnosis label)", 60))
    return files


if __name__ == "__main__":
    bundle = joblib.load(ROOT / "models" / "final_model.joblib")   # produced locally by 06_train.py
    rows = []
    for path, who, line in pick_sheffield() + pick_eegbci():
        t0 = time.time()
        row = {"file": path.name, "who": who, "line_freq": line}
        try:
            epochs, qc = prepare_upload(path, bundle["ch_names"], line_freq=line)
            row.update({k: qc.get(k) for k in ("status", "cap", "channels_in_file", "sfreq_in_file",
                                                "channels_interpolated", "clean_seconds")})
            row["bad_channels"] = len(qc.get("bad_channels", []))
            if epochs is not None:
                x = epochs.get_data().astype("float32")
                feats = M.subject_features(x, epochs.info, bundle["templates"])
                X = pd.DataFrame([feats])[bundle["features"]]
                row["p_autistic"] = round(float(bundle["model"].predict_proba(X)[:, 1][0]), 3)
        except Exception as e:
            row.update({"status": f"ERROR: {e}"})
        row["seconds"] = round(time.time() - t0, 1)
        print(row, flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "reports" / "outside_test.csv", index=False)
    print("files for manual upload are in", OUT)
