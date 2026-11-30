"""Download the first few minutes of the five seated task paradigms of SFARI_EEG (OpenNeuro ds006780).

Tasks: ASSR, AVSRT, Beepflash, FAST, IC. Motor is left out: it is recorded while walking on a treadmill.
Only children already in the resting-state study (ASD, TD and siblings that passed QC) are fetched.

OpenNeuro serves about 0.3 MB/s per connection, so whole files (~60 GB) would take most of a day.
BDF stores data in fixed-size records, so the script downloads the header plus the first
TASK_SECONDS of records and rewrites the record count in the header. The result is a valid,
shorter BDF file that MNE reads normally. Output: data/raw/ds006780_tasks/<sub>/eeg/.

    python scripts/10_download_tasks.py --workers 24
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from asd_eeg import config as C  # noqa: E402

TASKS = ("ASSR", "AVSRT", "Beepflash", "FAST", "IC")
TASK_SECONDS = 180
OUT = C.DATA / "raw" / "ds006780_tasks"
BASE = f"{C.S3_BUCKET}/{C.DATASET_ID}"


def get_range(url, a, b):
    r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
    r.raise_for_status()
    return r.content


def fetch_bdf(sub, task):
    """Write a truncated copy of <sub>'s run-01 BDF for <task>. Returns a status string."""
    stem = f"{sub}_task-{task}_run-01"
    dest = OUT / sub / "eeg" / f"{stem}_eeg.bdf"
    if dest.exists():
        return "skip"
    url = f"{BASE}/{sub}/eeg/{stem}_eeg.bdf"
    head = requests.head(url, timeout=60)
    if head.status_code != 200:
        return "missing"
    size = int(head.headers["Content-Length"])
    first = get_range(url, 0, 255)
    ns = int(first[252:256])
    hdr_len = 256 + 256 * ns
    hdr = bytearray(get_range(url, 0, hdr_len - 1))
    n_rec = int(hdr[236:244])
    rec_dur = float(hdr[244:252])
    spr_off = 256 + ns * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80)
    spr = [int(hdr[spr_off + 8 * i: spr_off + 8 * i + 8]) for i in range(ns)]
    rec_bytes = 3 * sum(spr)
    if n_rec < 0:                                   # unknown length -> infer from file size
        n_rec = (size - hdr_len) // rec_bytes
    keep = min(n_rec, int(round(TASK_SECONDS / rec_dur)))
    data = bytearray()
    step = 4_000_000 // rec_bytes * rec_bytes       # ~4 MB chunks, whole records
    for a in range(hdr_len, hdr_len + keep * rec_bytes, step):
        b = min(a + step, hdr_len + keep * rec_bytes) - 1
        data += get_range(url, a, b)
    hdr[236:244] = f"{keep:<8d}".encode()
    dest.parent.mkdir(parents=True, exist_ok=True)
    for side in ("channels.tsv", "events.tsv"):
        r = requests.get(f"{BASE}/{sub}/eeg/{stem}_{side}", timeout=60)
        if r.status_code == 200:
            (dest.parent / f"{stem}_{side}").write_bytes(r.content)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(bytes(hdr) + bytes(data))
    tmp.replace(dest)
    return f"ok {keep * rec_dur:.0f}s of {n_rec * rec_dur:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    sp = json.loads(C.SPLITS.read_text())
    subs = (list(sp["labels"]) + sp["siblings_heldout"])[: args.limit]
    jobs = [(s, t) for s in subs for t in TASKS]
    print(f"{len(subs)} children x {len(TASKS)} tasks = {len(jobs)} files, first {TASK_SECONDS}s each")
    log, failed = {}, []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_bdf, s, t): (s, t) for s, t in jobs}
        for f in tqdm(as_completed(futs), total=len(futs)):
            s, t = futs[f]
            try:
                log[f"{s}/{t}"] = f.result()
            except Exception as e:
                failed.append((s, t, repr(e)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "download_log.json").write_text(json.dumps(log, indent=1, sort_keys=True))
    print({k: sum(v.split()[0] == k for v in log.values()) for k in ("ok", "skip", "missing")})
    if failed:
        print(len(failed), "failed (re-run to retry):", failed[:10])
        sys.exit(1)


if __name__ == "__main__":
    main()
