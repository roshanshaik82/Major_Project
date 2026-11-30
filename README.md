# ASD EEG — shared pipeline (SFARI_EEG, OpenNeuro ds006780)

Shared protocol used by all three papers. Each paper trains its own model on top of
`data/derivatives/clean/` and **must** use the folds in `data/derivatives/splits.json`.

## Dataset facts (verified)
- SFARI_EEG multi-paradigm, CC0. BioSemi 64 ch, 512 Hz, **60 Hz line noise** (US).
- Resting state = **eyes-open**, up to 6 × 1-min blocks per child over 2 days.
- With resting EEG: 63 ASD, 40 TD, 26 siblings (before QC). Age 8–13.
- **Sex confound:** ASD 50 m / 13 f vs TD 20 m / 20 f. Always report a sex-only baseline.
- No family IDs → siblings cannot be grouped with probands; they are a separate held-out set.
- SRS-2 available for ~117 children (trait regression OK); ADOS only for 47 ASD (exploratory only).

## Setup
```bash
conda create -n asd-eeg python=3.11 -y
conda activate asd-eeg
pip install -r requirements.txt
```

## Windows
1. Install Miniconda, open **Anaconda Prompt**, `cd` into this folder.
2. `setup_windows.bat` (once) — creates the `asd-eeg` environment and installs `requirements.txt`.
3. `run_app.bat` — starts the interface at http://127.0.0.1:8501.

The app needs `models/`, `reports/`, `data/derivatives/` and `data/raw/ds006780/participants.tsv`
copied with the folder. Use `\` instead of `/` in the commands below on Windows.
Rebuilding the Word/PDF documents (`docs/build_*.py`) also needs LibreOffice with `soffice` on PATH.

## Run (in order)
```bash
python scripts/01_download.py            # ~5-6 GB, resting-state only, resumable
python scripts/02_preprocess.py --n-jobs 6
python scripts/03_qc_report.py           # -> reports/qc_report.md (paste into Methods)
python scripts/04_make_splits.py         # -> data/derivatives/splits.json
python scripts/05_features.py            # per-fold microstate templates + features
python scripts/06_train.py               # models, baselines, SHAP, permutation test, final model
python scripts/07_leakage_demo.py        # epoch-wise vs participant-wise split
python scripts/08_sheffield.py           # needs Sheffield files in data/raw/sheffield
python scripts/10_download_tasks.py      # first 180 s of the 5 task paradigms (~12 GB)
python scripts/11_preprocess_tasks.py --n-jobs 6
python scripts/12_features_tasks.py
python scripts/13_train_tasks.py         # each paradigm, early/late fusion
python scripts/14_nested_selection.py    # paradigm chosen inside each training fold
streamlit run app/streamlit_app.py       # interface
python docs/build_paper.py; python docs/build_report.py; python docs/build_summary.py
```
Settings (filters, ICA, thresholds, seed) live only in `src/asd_eeg/config.py`.

## Rules for every paper
1. Split by **participant**, never by epoch. Use `splits.json`.
2. Fit scalers / feature selection / SHAP selection **inside** the training fold only.
3. Report subject-level metrics (aggregate epoch predictions per child).
4. Report the sex-only baseline next to your model.
5. Cite the dataset: SFARI_EEG multi-paradigm dataset, OpenNeuro ds006780 v1.0.0.
