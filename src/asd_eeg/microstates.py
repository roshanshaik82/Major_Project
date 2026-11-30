"""EEG microstates: modified K-means templates, backfitting, and subject-level features.

All features are computed per CHILD (whole recording), never per epoch, so a child is a
single sample in every model -> no epoch-level leakage.
"""
from __future__ import annotations

import itertools
from collections import Counter

import mne
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, hilbert

from . import config as C

K = 4
STATES = [f"MS{i + 1}" for i in range(K)]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
MS_BAND = (2.0, 20.0)          # standard microstate band (Michel & Koenig 2018); segmentation only
MIN_SEG_MS = 30.0              # segments shorter than 30 ms are merged into the preceding one
REGIONS = {
    "frontal": ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8"],
    "central": ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6"],
    "temporal": ["FT7", "FT8", "T7", "T8", "TP7", "TP8"],
    "parietal": ["CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "P9", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "P10"],
    "occipital": ["PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz"],
}


# ------------------------------------------------------------------ data
def load_subject(sub: str) -> tuple[np.ndarray, mne.Info]:
    """Return cleaned data (n_epochs, n_ch, n_times) in volts and the MNE info."""
    ep = mne.read_epochs(C.CLEAN / f"{sub}_task-{C.TASK}_clean-epo.fif", preload=True, verbose="ERROR")
    ep.set_eeg_reference("average", verbose="ERROR")
    return ep.get_data().astype(np.float32), ep.info


def ms_band(x: np.ndarray, sfreq: float) -> np.ndarray:
    """2-20 Hz copy used for clustering and backfitting."""
    return mne.filter.filter_data(x.astype(np.float64), sfreq, *MS_BAND, verbose="ERROR").astype(np.float32)


def gfp_peaks(x: np.ndarray, max_peaks: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-norm topographies at GFP peaks. x: (n_epochs, n_ch, n_times) -> (n_peaks, n_ch)."""
    maps = []
    for e in x:
        gfp = e.std(axis=0)
        idx, _ = find_peaks(gfp, distance=2)
        maps.append(e[:, idx].T)
    m = np.concatenate(maps)
    if len(m) > max_peaks:
        m = m[rng.choice(len(m), max_peaks, replace=False)]
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# ------------------------------------------------------------------ clustering
def modified_kmeans(X: np.ndarray, k: int = K, n_init: int = 20, max_iter: int = 300,
                    tol: float = 1e-6, seed: int = C.SEED) -> tuple[np.ndarray, float]:
    """Polarity-invariant modified K-means (Pascual-Marqui et al., 1995).

    X: (n_samples, n_ch), rows unit-norm. Returns templates (k, n_ch) and GEV.
    """
    rng = np.random.default_rng(seed)
    best, best_gev = None, -np.inf
    sq = (X ** 2).sum(1)
    for _ in range(n_init):
        maps = X[rng.choice(len(X), k, replace=False)].copy()
        prev = np.inf
        for _ in range(max_iter):
            corr = X @ maps.T                              # unit-norm -> correlation-like
            lab = np.abs(corr).argmax(1)
            for j in range(k):
                Xj = X[lab == j]
                if len(Xj) == 0:
                    maps[j] = X[rng.integers(len(X))]
                    continue
                # first eigenvector of the scatter matrix = polarity-invariant centroid
                _, v = np.linalg.eigh(Xj.T @ Xj)
                maps[j] = v[:, -1]
            resid = (sq - (np.abs(X @ maps.T).max(1)) ** 2).sum()
            if abs(prev - resid) / max(resid, 1e-12) < tol:
                break
            prev = resid
        gev = (np.abs(X @ maps.T).max(1) ** 2).sum() / sq.sum()
        if gev > best_gev:
            best, best_gev = maps.copy(), gev
    return best, float(best_gev)


def order_templates(maps: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
    """Re-order (and fix polarity of) templates to best match a reference set."""
    if reference is None:
        return maps
    cost = -np.abs(reference @ maps.T)
    _, cols = linear_sum_assignment(cost)
    out = maps[cols]
    sign = np.sign((reference * out).sum(1))
    return out * sign[:, None]


# ------------------------------------------------------------------ backfitting
def backfit(e: np.ndarray, maps: np.ndarray, min_seg: int) -> tuple[np.ndarray, np.ndarray]:
    """Label every sample of one epoch. e: (n_ch, n_times). Returns labels and |corr|."""
    norm = np.linalg.norm(e, axis=0) + 1e-20
    corr = np.abs(maps @ e) / norm                       # maps are unit norm
    lab = corr.argmax(0)
    # merge too-short segments into the preceding segment (temporal smoothing)
    runs = _runs(lab)
    for i, (s, l, ln) in enumerate(runs):
        if ln < min_seg and i > 0:
            lab[s:s + ln] = lab[s - 1]
    return lab, corr.max(0)


def _runs(lab: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, label, length) for each run of identical labels."""
    change = np.flatnonzero(np.diff(lab)) + 1
    starts = np.r_[0, change]
    lens = np.diff(np.r_[starts, len(lab)])
    return [(int(s), int(lab[s]), int(n)) for s, n in zip(starts, lens)]


# ------------------------------------------------------------------ features
def _entropy(counts) -> float:
    p = np.asarray(list(counts), float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def lempel_ziv(seq: list[int]) -> float:
    """Normalised LZ76 complexity of a symbolic sequence."""
    s = "".join(map(str, seq))
    n = len(s)
    if n < 2:
        return 0.0
    i, c, l, k, k_max = 0, 1, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            k_max = max(k, k_max)
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    base = max(len(set(s)), 2)
    return float(c * np.log(n) / np.log(base) / n)


def band_envelopes(x: np.ndarray, sfreq: float) -> dict[str, np.ndarray]:
    """Channel-averaged band power envelope, per band: (n_epochs, n_times)."""
    out = {}
    for b, (lo, hi) in BANDS.items():
        xf = mne.filter.filter_data(x.astype(np.float64), sfreq, lo, hi, verbose="ERROR")
        out[b] = (np.abs(hilbert(xf, axis=-1)) ** 2).mean(axis=1)
    return out


def subject_features(x: np.ndarray, info: mne.Info, maps: np.ndarray) -> dict[str, float]:
    """All microstate features for one child (whole recording)."""
    sf = info["sfreq"]
    xs = ms_band(x, sf)
    min_seg = int(round(MIN_SEG_MS / 1000 * sf))
    labels, durs, all_seq = [], {k: [] for k in range(K)}, []
    gev_num, gfp2_sum = np.zeros(K), 0.0
    for e in xs:
        lab, cor = backfit(e, maps, min_seg)
        labels.append(lab)
        gfp = e.std(axis=0)
        for k in range(K):
            m = lab == k
            gev_num[k] += ((gfp[m] * cor[m]) ** 2).sum()
        gfp2_sum += (gfp ** 2).sum()
        runs = _runs(lab)
        for s, l, ln in runs[1:-1]:                    # edge segments are truncated -> skip
            durs[l].append(ln / sf * 1000)
        all_seq.append([l for _, l, _ in runs])
    lab_all = np.concatenate(labels)
    total_sec = len(lab_all) / sf
    f: dict[str, float] = {}

    # --- temporal
    for k, name in enumerate(STATES):
        f[f"{name}_duration_ms"] = float(np.mean(durs[k])) if durs[k] else 0.0
        f[f"{name}_coverage"] = float((lab_all == k).mean())
        f[f"{name}_occurrence_per_s"] = len(durs[k]) / total_sec
        f[f"{name}_gev"] = float(gev_num[k] / gfp2_sum)

    # --- transitions / higher-order (on run-collapsed sequences, within epochs)
    trans = np.zeros((K, K))
    trigrams = Counter()
    for seq in all_seq:
        for a, b in zip(seq[:-1], seq[1:]):
            trans[a, b] += 1
        trigrams.update(zip(seq, seq[1:], seq[2:]))
    for a, b in itertools.permutations(range(K), 2):
        row = trans[a].sum()
        f[f"trans_{STATES[a]}_to_{STATES[b]}"] = float(trans[a, b] / row) if row else 0.0
    f["transition_entropy"] = _entropy(trans.ravel())
    f["trigram_entropy"] = _entropy(trigrams.values())

    # --- complexity
    n_trans = sum(len(s) - 1 for s in all_seq)
    f["switching_rate_per_s"] = n_trans / total_sec
    f["lempel_ziv"] = float(np.mean([lempel_ziv(s) for s in all_seq if len(s) > 5]))
    for k, name in enumerate(STATES):
        d = np.round(np.asarray(durs[k]) / (1000 / sf)).astype(int)
        f[f"{name}_dwell_entropy"] = _entropy(Counter(d).values()) if len(d) else 0.0
    f["total_gev"] = float(gev_num.sum() / gfp2_sum)

    # --- state-specific spectral power: band envelope during state k / overall band envelope
    env = band_envelopes(x, sf)
    lab3 = np.stack(labels)
    for b, pw in env.items():
        overall = pw.mean()
        for k, name in enumerate(STATES):
            m = lab3 == k
            f[f"{name}_{b}_relpow"] = float(np.log(pw[m].mean() / overall)) if m.any() else 0.0
    return f


def conventional_features(x: np.ndarray, info: mne.Info) -> dict[str, float]:
    """Baseline WITHOUT microstates: regional relative band power (Welch)."""
    psd, freqs = mne.time_frequency.psd_array_welch(x.astype(np.float64), info["sfreq"], fmin=1, fmax=45,
                                                    n_fft=int(info["sfreq"] * 2), verbose="ERROR")
    psd = psd.mean(0)                                   # avg over epochs -> (n_ch, n_freqs)
    total = psd.sum(1, keepdims=True)
    f = {}
    for r, chans in REGIONS.items():
        idx = [info.ch_names.index(c) for c in chans if c in info.ch_names]
        for b, (lo, hi) in BANDS.items():
            fm = (freqs >= lo) & (freqs < hi)
            f[f"{r}_{b}_relpow"] = float((psd[idx][:, fm].sum(1) / total[idx, 0]).mean())
    return f


FEATURE_GROUPS = {
    "temporal": lambda c: any(c.endswith(s) for s in ("_duration_ms", "_coverage", "_occurrence_per_s", "_gev")) and c != "total_gev",
    "transition": lambda c: c.startswith("trans_") or c in ("transition_entropy", "trigram_entropy"),
    "complexity": lambda c: c in ("switching_rate_per_s", "lempel_ziv", "total_gev") or c.endswith("_dwell_entropy"),
    "state_spectral": lambda c: c.startswith("MS") and c.endswith("_relpow"),
}
