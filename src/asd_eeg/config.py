"""Shared settings for every paper. Change values here, not inside scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw" / "ds006780"          # downloaded BIDS subset
DERIV = DATA / "derivatives"
CLEAN = DERIV / "clean"                  # cleaned epochs, one file per subject
QC = DERIV / "qc"                        # per-subject QC json + summary tables
SPLITS = DERIV / "splits.json"

# ---- dataset ----
DATASET_ID = "ds006780"
S3_BUCKET = "https://s3.amazonaws.com/openneuro.org"
TASK = "Restingstate"                    # 1-min eyes-open blocks, up to 6 per child
GROUPS = ("ASD", "TD", "ASD SIBLING")

# ---- preprocessing ----
LINE_FREQ = 60.0                         # US recording -> 60 Hz, NOT 50
ICA_BAND = (1.0, 100.0)                  # ICLabel was trained on 1-100 Hz, avg-ref data
FINAL_BAND = (1.0, 45.0)
FINAL_SFREQ = 256.0                      # papers may resample further (e.g. 128 / 200)
ICA_N_COMPONENTS = 20
ICA_METHOD = "infomax"                   # extended infomax, as ICLabel expects
ICLABEL_REJECT = ("eye blink", "muscle artifact", "heart beat", "line noise", "channel noise")
ICLABEL_THRESHOLD = 0.70
BAD_CHAN_Z = 3.5                         # robust z of log-variance / low neighbour correlation
EPOCH_LEN = 2.0                          # seconds, non-overlapping
EPOCH_PTP_UV = 150.0                     # peak-to-peak rejection threshold (microvolts)

# ---- inclusion ----
MIN_CLEAN_SECONDS = 60.0                 # need >= 1 min of clean data to be included
MAX_BAD_CHANNEL_FRAC = 0.20

# ---- splits ----
N_FOLDS = 5
SEED = 42
