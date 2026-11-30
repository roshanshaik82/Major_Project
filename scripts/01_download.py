"""Download participants.tsv + resting-state EEG runs of SFARI_EEG (OpenNeuro ds006780).

Only the Restingstate task is fetched (~40 MB per child, ~5-6 GB total).
Safe to re-run: files already on disk with the right size are skipped.

    python scripts/01_download.py                # everyone with resting-state
    python scripts/01_download.py --limit 3      # quick test with 3 children
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402

TOP_FILES = ["participants.tsv", "participants.json", "dataset_description.json", "README"]
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_keys(prefix: str) -> list[tuple[str, int]]:
    """List (key, size) for every S3 object under prefix (handles pagination)."""
    out, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = requests.get(C.S3_BUCKET, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", NS):
            out.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        if root.find("s3:IsTruncated", NS).text != "true":
            return out
        token = root.find("s3:NextContinuationToken", NS).text


def fetch(key: str, size: int | None, dest_root: Path) -> str:
    rel = key.split(f"{C.DATASET_ID}/", 1)[1]
    dest = dest_root / rel
    if size is not None and dest.exists() and dest.stat().st_size == size:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(f"{C.S3_BUCKET}/{key}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if size is not None and tmp.stat().st_size != size:
        tmp.unlink()
        raise IOError(f"size mismatch for {key}")
    tmp.replace(dest)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only first N children (testing)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    C.RAW.mkdir(parents=True, exist_ok=True)
    for name in TOP_FILES:
        fetch(f"{C.DATASET_ID}/{name}", None, C.RAW)

    parts = pd.read_csv(C.RAW / "participants.tsv", sep="\t")
    keep = parts[(parts["completed_Resting_state"] == "yes") & parts["group"].isin(C.GROUPS)]
    subs = keep["participant_id"].tolist()[: args.limit]
    print(f"{len(subs)} children with resting-state EEG: {keep['group'].value_counts().to_dict()}")

    jobs = []
    for s in tqdm(subs, desc="listing"):
        jobs += list_keys(f"{C.DATASET_ID}/{s}/eeg/{s}_task-{C.TASK}")
        jobs += list_keys(f"{C.DATASET_ID}/{s}/{s}_scans.tsv")
    total_gb = sum(sz for _, sz in jobs) / 1e9
    print(f"{len(jobs)} files, {total_gb:.2f} GB")

    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, k, sz, C.RAW): k for k, sz in jobs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="download"):
            try:
                fut.result()
            except Exception as e:  # keep going, report at the end
                failed.append((futs[fut], str(e)))
    if failed:
        print(f"\n{len(failed)} FAILED (re-run the script to retry):")
        for k, e in failed[:20]:
            print("  ", k, e)
        sys.exit(1)
    print("done ->", C.RAW)


if __name__ == "__main__":
    main()
