"""Clean the task recordings from 10_download_tasks.py with exactly the resting-state protocol.

Each task file (first 180 s) goes through clean_raw(): notch, 1-100 Hz, bad channels, average reference,
ICA + ICLabel, 1-45 Hz, 256 Hz, 2-s epochs, 150 uV rejection, at least 60 s of clean data.
The task EEG is treated as continuous "task-state" EEG; stimulus events are not used.

    python scripts/11_preprocess_tasks.py --n-jobs 14
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg.preprocessing import clean_raw, load_run  # noqa: E402

RAW_T = C.DATA / "raw" / "ds006780_tasks"
CLEAN_T = C.DERIV / "clean_tasks"
QC_T = C.DERIV / "qc_tasks"
TASKS = ("ASSR", "AVSRT", "Beepflash", "FAST", "IC")


def clean_one(sub, task):
    qc = {"participant_id": sub, "task": task, "status": "ok"}
    out = QC_T / f"{sub}_task-{task}_qc.json"
    try:
        bdf = RAW_T / sub / "eeg" / f"{sub}_task-{task}_run-01_eeg.bdf"
        if not bdf.exists():                      # not downloaded yet: no QC file, so a re-run retries it
            return {**qc, "status": "no_file"}
        epochs, qc = clean_raw(load_run(bdf), qc)
        if epochs is not None and qc["status"] == "ok":
            epochs.save(CLEAN_T / f"{sub}_task-{task}_clean-epo.fif", overwrite=True)
    except Exception as e:
        qc.update({"status": "error", "error": repr(e), "trace": traceback.format_exc()[-1200:]})
    out.write_text(json.dumps(qc, indent=1))
    return qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--subjects", nargs="*")
    args = ap.parse_args()
    CLEAN_T.mkdir(parents=True, exist_ok=True)
    QC_T.mkdir(parents=True, exist_ok=True)
    sp = json.loads(C.SPLITS.read_text())
    subs = args.subjects or (list(sp["labels"]) + sp["siblings_heldout"])
    jobs = [(s, t) for s in subs for t in TASKS if not (QC_T / f"{s}_task-{t}_qc.json").exists()]
    print(f"cleaning {len(jobs)} task recordings with {args.n_jobs} workers")
    res = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(clean_one)(s, t) for s, t in jobs)
    bad = [r for r in res if r["status"] != "ok"]
    print(f"{len(res) - len(bad)} ok, {len(bad)} not ok")
    for r in bad[:30]:
        print(" ", r["participant_id"], r["task"], r["status"], r.get("error", ""))


if __name__ == "__main__":
    main()
