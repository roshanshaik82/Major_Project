"""Clean every downloaded child's resting EEG (shared protocol steps 1-2).

    python scripts/02_preprocess.py --n-jobs 6
    python scripts/02_preprocess.py --subjects sub-10025 sub-10036
"""
import argparse
import sys
import traceback
from pathlib import Path

from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg.preprocessing import _save_qc, clean_subject  # noqa: E402


def safe(sub):
    try:
        return clean_subject(sub)
    except Exception as e:
        return _save_qc({"participant_id": sub, "status": "error", "error": repr(e),
                         "trace": traceback.format_exc()[-1500:]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--redo", action="store_true", help="re-clean subjects already done")
    args = ap.parse_args()

    subs = args.subjects or sorted(p.name for p in C.RAW.glob("sub-*") if p.is_dir())
    if not args.redo:
        subs = [s for s in subs if not (C.QC / f"{s}_qc.json").exists()]
    print(f"cleaning {len(subs)} children with {args.n_jobs} workers")
    res = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(safe)(s) for s in subs)
    for r in res:
        if r["status"] != "ok":
            print(r["participant_id"], r["status"], r.get("error", ""))


if __name__ == "__main__":
    main()
