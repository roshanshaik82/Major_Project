"""Shared resting-state cleaning pipeline (identical for all three papers).

load runs -> 64 EEG chans + montage -> notch 60 Hz harmonics -> 1-100 Hz
-> detect & interpolate bad channels -> average reference -> extended-infomax ICA
-> ICLabel removes eye / muscle / heart / line / channel-noise components
-> 1-45 Hz -> resample 256 Hz -> 2 s epochs -> peak-to-peak rejection
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne_icalabel import label_components

from . import config as C

mne.set_log_level("ERROR")


def run_files(sub: str) -> list[Path]:
    return sorted((C.RAW / sub / "eeg").glob(f"{sub}_task-{C.TASK}_run-*_eeg.bdf"))


def load_run(bdf: Path) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_bdf(bdf, preload=True)
    chans = pd.read_csv(str(bdf).replace("_eeg.bdf", "_channels.tsv"), sep="\t")
    eeg = chans.loc[chans["type"].str.upper() == "EEG", "name"].tolist()
    raw.pick([c for c in eeg if c in raw.ch_names])
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    raw.set_montage("biosemi64", on_missing="warn")
    # drop the few seconds before the 'Recording_start' trigger, if present
    ev = Path(str(bdf).replace("_eeg.bdf", "_events.tsv"))
    if ev.exists():
        e = pd.read_csv(ev, sep="\t")
        start = e.loc[e["trial_type"] == "Recording_start", "onset"]
        if len(start) and start.iloc[0] < raw.times[-1] - 10:
            raw.crop(tmin=float(start.iloc[0]))
    return raw


def find_bad_channels(raw: mne.io.BaseRaw) -> list[str]:
    """Flat channels + robust-z outliers on log-variance and neighbour correlation.

    BioSemi BDF data are reference-free (relative to the CMS electrode, which sits next
    to P1/Pz/PO3). Channels near CMS therefore look tiny before re-referencing, so the
    statistics are computed on a median-referenced copy (robust to the bad channels).
    """
    x = raw.get_data()
    flat = x.std(axis=1) < 1e-7
    x = x - np.median(x[~flat], axis=0, keepdims=True)
    sd = x.std(axis=1)

    def robust_z(v):
        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826 + 1e-12
        return (v - med) / mad

    z_var = robust_z(np.log(sd + 1e-12))
    corr = np.corrcoef(x)
    np.fill_diagonal(corr, np.nan)
    # median of each channel's 5 highest correlations ~ agreement with its neighbours
    top = -np.sort(-np.nan_to_num(np.abs(corr), nan=0.0), axis=1)[:, :5]
    z_corr = robust_z(np.median(top, axis=1))
    bad = flat | (np.abs(z_var) > C.BAD_CHAN_Z) | (z_corr < -C.BAD_CHAN_Z)
    return [raw.ch_names[i] for i in np.where(bad)[0]]


def clean_subject(sub: str) -> dict:
    """Clean one child's resting EEG. Writes epochs .fif + QC json, returns the QC dict."""
    C.CLEAN.mkdir(parents=True, exist_ok=True)
    C.QC.mkdir(parents=True, exist_ok=True)
    qc: dict = {"participant_id": sub, "status": "ok"}
    files = run_files(sub)
    qc["n_runs"] = len(files)
    if not files:
        qc["status"] = "no_runs"
        return _save_qc(qc)

    raws = [load_run(f) for f in files]
    common = [c for c in raws[0].ch_names if all(c in r.ch_names for r in raws)]
    raws = [r.pick(common) for r in raws]
    raw = mne.concatenate_raws(raws)          # adds BAD boundary annotations between runs
    epochs, qc = clean_raw(raw, qc)
    if epochs is not None:
        epochs.save(C.CLEAN / f"{sub}_task-{C.TASK}_clean-epo.fif", overwrite=True)
    return _save_qc(qc)


def _norm(name: str) -> str:
    return name.strip().strip(".").replace(" ", "").upper()


def load_any(path: str | Path) -> mne.io.BaseRaw:
    """Load an outside recording (.bdf/.edf/.set/.fif) and give it electrode positions.

    Accepts BioSemi-64 / 10-20 / 10-10 / 10-05 labels (case and trailing dots ignored, e.g. 'Fc5.' -> 'FC5')
    and BioSemi-128 labels (A1..D32). Channels without a known position are dropped.
    """
    raw = mne.io.read_raw(str(path), preload=True)
    for cap in ("biosemi64", "standard_1005", "biosemi128"):
        mont = mne.channels.make_standard_montage(cap)
        lookup = {_norm(c): c for c in mont.ch_names}
        rename, seen = {}, set()
        for c in raw.ch_names:
            k = lookup.get(_norm(c))
            if k and k not in seen:
                rename[c], seen = k, seen | {k}
        need = 19 if cap == "standard_1005" else 32
        if len(rename) >= need:
            break
    else:
        raise ValueError(f"could not match the channel names to a known EEG cap (found e.g. {raw.ch_names[:5]}); "
                         "expected 10-20 style labels such as Fp1, Cz, Oz, or BioSemi A1..D32")
    raw.pick(list(rename))
    raw.rename_channels(rename)
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    raw.set_montage(mont)
    raw.info["description"] = cap
    return raw


def prepare_upload(path: str | Path, target_ch: list[str], line_freq: float = C.LINE_FREQ):
    """Outside recording -> cleaned epochs on the model's 64 BioSemi electrodes.

    Returns (epochs | None, qc). Cleaning is the same protocol as training; afterwards the data are
    spline-interpolated onto the BioSemi-64 grid, which fills missing electrodes and converts other caps.
    """
    raw = load_any(path)
    qc = {"status": "ok", "cap": raw.info["description"], "channels_in_file": len(raw.ch_names),
          "sfreq_in_file": raw.info["sfreq"], "line_freq": line_freq}
    epochs, qc = clean_raw(raw, qc, line_freq=line_freq)
    if epochs is None or qc["status"] != "ok":
        return None, qc
    b64 = mne.channels.make_standard_montage("biosemi64")
    present = set(epochs.ch_names)
    qc["channels_interpolated"] = sum(c not in present for c in target_ch)
    if qc["cap"] != "biosemi64" or qc["channels_interpolated"]:
        epochs = epochs.interpolate_to(b64, method="spline")
    epochs.pick(list(target_ch))
    epochs.set_eeg_reference("average")
    return epochs, qc


def clean_raw(raw: mne.io.BaseRaw, qc: dict | None = None, line_freq: float = C.LINE_FREQ) -> tuple[mne.Epochs | None, dict]:
    """Run the shared cleaning protocol on a continuous recording (modifies raw in place)."""
    qc = qc if qc is not None else {"status": "ok"}
    qc["raw_seconds"] = round(raw.times[-1], 1)

    nyq = raw.info["sfreq"] / 2
    raw.notch_filter(np.arange(line_freq, nyq, line_freq))
    raw.filter(C.ICA_BAND[0], min(C.ICA_BAND[1], nyq - 5))

    bads = find_bad_channels(raw)
    qc["bad_channels"] = bads
    qc["bad_channel_frac"] = round(len(bads) / len(raw.ch_names), 3)
    if qc["bad_channel_frac"] > C.MAX_BAD_CHANNEL_FRAC:
        qc["status"] = "too_many_bad_channels"
        return None, qc
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")

    rank = len(raw.ch_names) - len(bads) - 1     # interpolation + avg ref reduce rank
    n_comp = int(min(C.ICA_N_COMPONENTS, rank))
    ica = mne.preprocessing.ICA(n_components=n_comp, method=C.ICA_METHOD,
                                fit_params=dict(extended=True), random_state=C.SEED,
                                max_iter="auto")
    ica.fit(raw, reject_by_annotation=True)
    labels = label_components(raw, ica, method="iclabel")
    exclude = [i for i, (lab, p) in enumerate(zip(labels["labels"], labels["y_pred_proba"]))
               if lab in C.ICLABEL_REJECT and p >= C.ICLABEL_THRESHOLD]
    qc["ica_components"] = n_comp
    qc["ica_removed"] = {str(i): labels["labels"][i] for i in exclude}
    ica.apply(raw, exclude=exclude)

    raw.filter(*C.FINAL_BAND)
    raw.resample(C.FINAL_SFREQ)

    epochs = mne.make_fixed_length_epochs(raw, duration=C.EPOCH_LEN, reject_by_annotation=True,
                                          preload=True)
    n_before = len(epochs)
    epochs.drop_bad(reject=dict(eeg=C.EPOCH_PTP_UV * 1e-6))
    qc["epochs_total"] = n_before
    qc["epochs_kept"] = len(epochs)
    qc["clean_seconds"] = len(epochs) * C.EPOCH_LEN
    if qc["clean_seconds"] < C.MIN_CLEAN_SECONDS:
        qc["status"] = "too_little_clean_data"
    return epochs, qc


def _save_qc(qc: dict) -> dict:
    with open(C.QC / f"{qc['participant_id']}_qc.json", "w") as f:
        json.dump(qc, f, indent=2)
    return qc
