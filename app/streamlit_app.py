"""EEG microstate analyser: test interface for the ASD microstate project.

Run:  conda activate asd-eeg && streamlit run app/streamlit_app.py
(theme in .streamlit/config.toml; binds to 127.0.0.1 only)
"""
import json
import sys
import tempfile
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asd_eeg import config as C  # noqa: E402
from asd_eeg import microstates as M  # noqa: E402
from asd_eeg.preprocessing import prepare_upload  # noqa: E402

st.set_page_config(page_title="EEG Microstate Analyser", layout="wide", initial_sidebar_state="expanded")
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"

# ------------------------------------------------------------------ design tokens
INK, SLATE, RULE, PANEL, TEAL = "#17212B", "#5A6675", "#E2E6EB", "#F6F8FA", "#0E6B73"
ASD_C, TD_C = "#A23B52", "#2F6DA8"
STATE_C = ["#3B6FB6", "#C9862B", "#3E9A6B", "#8E4A9E"]

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": SLATE,
    "axes.edgecolor": RULE, "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "normal", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "savefig.dpi": 200,
})

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
  [data-testid="stHeader"] {{ background: transparent; }}
  h1 {{ font-size: 1.75rem !important; letter-spacing: -0.01em; margin-bottom: 0 !important; }}
  .lede {{ color: {SLATE}; font-size: 1rem; margin: .25rem 0 1.1rem; max-width: 70ch; }}
  .notice {{ border-left: 3px solid {TEAL}; padding: .35rem 0 .35rem .8rem; color: {SLATE};
             font-size: .88rem; margin-bottom: 1.4rem; }}
  .notice b {{ color: {INK}; }}
  [data-testid="stMetricValue"] {{ font-size: 1.45rem; font-variant-numeric: tabular-nums; }}
  [data-testid="stMetricLabel"] p {{ color: {SLATE}; font-size: .82rem; }}
  .facts {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid {RULE};
            border-bottom: 1px solid {RULE}; margin: .4rem 0 1.6rem; }}
  .facts div {{ padding: .7rem .2rem; }}
  .facts span {{ display: block; color: {SLATE}; font-size: .8rem; }}
  .facts strong {{ font-size: 1.15rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .verdict {{ font-size: 2.6rem; font-weight: 600; line-height: 1; font-variant-numeric: tabular-nums; }}
  .verdict-label {{ color: {SLATE}; font-size: .85rem; margin-top: .35rem; }}
  .call {{ font-weight: 600; margin-top: .9rem; }}
  .scale {{ position: relative; height: 10px; margin: 1.2rem 0 .3rem;
            background: linear-gradient(90deg, {TD_C}22 0 50%, {ASD_C}22 50% 100%); border-radius: 2px; }}
  .scale .mid {{ position: absolute; left: 50%; top: -5px; bottom: -5px; width: 1px; background: {SLATE}; }}
  .scale .pin {{ position: absolute; top: -6px; width: 4px; height: 22px; margin-left: -2px;
                 background: {INK}; border-radius: 1px; }}
  .scale-ends {{ position: relative; display: flex; justify-content: space-between; color: {SLATE};
                 font-size: .78rem; }}
  .scale-ends .half {{ position: absolute; left: 50%; transform: translateX(-50%); }}
  .note {{ color: {SLATE}; font-size: .82rem; margin-top: .8rem; max-width: 46ch; }}
  .empty {{ border: 1px dashed {RULE}; padding: 2.4rem 1.6rem; color: {SLATE}; text-align: center;
            margin-top: 1rem; }}
  .empty b {{ color: {INK}; }}
  .sb-title {{ font-weight: 600; font-size: 1rem; margin-bottom: .2rem; }}
  .sb-small {{ color: {SLATE}; font-size: .8rem; line-height: 1.45; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {RULE}; }}
  .stTabs [data-baseweb="tab"] {{ padding-left: 0; padding-right: 0; }}
  h3 {{ font-size: 1.1rem !important; margin-top: 1.6rem !important; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_resource
def load_model():
    # joblib = pickle: safe here only because this file is produced locally by scripts/06_train.py.
    # Never load a model file received from someone else.
    return joblib.load(ROOT / "models" / "final_model.joblib")


@st.cache_data
def load_tables():
    oof = pd.read_csv(REP / "oof_predictions.csv", index_col=0)
    sib = pd.read_csv(REP / "sibling_predictions.csv", index_col=0)
    parts = pd.read_csv(C.RAW / "participants.tsv", sep="\t", na_values=["n/a"]).set_index("participant_id")
    return oof, sib, parts


GROUP_NAME = {"ASD": "Autistic", "TD": "Typically developing", "ASD SIBLING": "Sibling of autistic child"}
BAND = {"delta": "delta", "theta": "theta", "alpha": "alpha", "beta": "beta", "gamma": "gamma"}


def pretty(f):
    """Readable label for a feature name."""
    p = f.split("_")
    if f.startswith("trans_"):
        return f"Transitions {p[1]} → {p[3]}"
    if f.endswith("_relpow"):
        return f"{p[0]} {p[1]} power"
    rest = {"duration_ms": "mean duration", "coverage": "coverage", "occurrence_per_s": "occurrences per second",
            "gev": "explained variance", "dwell_entropy": "dwell-time entropy"}
    if p[0].startswith("MS") and len(p) > 1:
        return f"{p[0]} {rest.get('_'.join(p[1:]), '_'.join(p[1:]))}"
    return {"transition_entropy": "Transition entropy", "trigram_entropy": "Three-state sequence entropy",
            "switching_rate_per_s": "State switches per second", "lempel_ziv": "Sequence complexity (Lempel-Ziv)",
            "total_gev": "Total explained variance"}.get(f, f)


def info_for(ch_names):
    info = mne.create_info(list(ch_names), C.FINAL_SFREQ, "eeg")
    info.set_montage("biosemi64")
    return info


# ------------------------------------------------------------------ plots
def plot_maps(templates, ch_names):
    info = info_for(ch_names)
    fig, ax = plt.subplots(1, 4, figsize=(8, 2.3))
    for k in range(4):
        mne.viz.plot_topomap(templates[k], info, axes=ax[k], show=False, contours=0, cmap="RdBu_r",
                             sensors=False)
        ax[k].set_title(M.STATES[k], color=STATE_C[k], fontweight="bold", loc="center")
    fig.tight_layout()
    return fig


def plot_sequence(x, sfreq, templates, seconds=4):
    xs = M.ms_band(x[: int(np.ceil(seconds / C.EPOCH_LEN))], sfreq)
    min_seg = int(round(M.MIN_SEG_MS / 1000 * sfreq))
    labs = np.concatenate([M.backfit(e, templates, min_seg)[0] for e in xs])
    gfp = np.concatenate([e.std(0) for e in xs]) * 1e6
    t = np.arange(len(gfp)) / sfreq
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 2.7), sharex=True, gridspec_kw={"height_ratios": [5, 1]})
    for k in range(4):
        a1.fill_between(t, 0, gfp, where=labs == k, color=STATE_C[k], alpha=0.85, lw=0, step="mid",
                        label=M.STATES[k])
        a2.fill_between(t, 0, 1, where=labs == k, color=STATE_C[k], lw=0, step="mid")
    a1.plot(t, gfp, c=INK, lw=0.6)
    a1.set_ylabel("GFP (µV)"); a1.set_ylim(0, None); a1.margins(x=0)
    a1.legend(ncol=4, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.22), handlelength=1)
    a1.set_title("Microstate sequence, first 4 s", pad=14)
    a2.set_yticks([]); a2.spines[["left"]].set_visible(False); a2.set_xlabel("time (s)")
    fig.tight_layout(h_pad=0.2)
    return fig


def plot_contributions(sv, n=10):
    vals = pd.Series(sv.values, index=sv.feature_names)
    order = vals.abs().sort_values(ascending=False).index
    top = vals[order[:n]]
    rest = vals[order[n:]].sum()
    labels = [pretty(f) for f in top.index] + [f"{len(vals) - n} other features"]
    v = list(top.values) + [rest]
    fig, ax = plt.subplots(figsize=(10.5, 0.36 * (n + 1) + 1.0))
    y = np.arange(len(v))[::-1]
    ax.barh(y, v, color=[ASD_C if a > 0 else TD_C for a in v], height=0.62)
    ax.axvline(0, c=SLATE, lw=0.8)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=INK)
    lim = max(abs(a) for a in v) * 1.25
    ax.set_xlim(-lim, lim)
    for yy, a in zip(y, v):
        ax.text(a + (0.02 * lim if a > 0 else -0.02 * lim), yy, f"{a:+.2f}", va="center",
                ha="left" if a > 0 else "right", fontsize=8, color=SLATE)
    ax.set_xlabel("contribution to the model output (log-odds)")
    ax.text(-lim, len(v) - 0.2, "← toward typically developing", color=TD_C, fontsize=8, va="bottom")
    ax.text(lim, len(v) - 0.2, "toward autistic →", color=ASD_C, fontsize=8, va="bottom", ha="right")
    ax.spines[["left"]].set_visible(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ result view
def scale_html(p):
    return (f'<div class="scale"><div class="mid"></div><div class="pin" style="left:{100 * p:.1f}%"></div></div>'
            f'<div class="scale-ends"><span>0 &nbsp;typically developing</span><span class="half">0.5</span>'
            f'<span>autistic &nbsp;1</span></div>')


def facts_html(items):
    return '<div class="facts">' + "".join(f"<div><span>{k}</span><strong>{v}</strong></div>" for k, v in items) + "</div>"


def analyse(x, info, bundle):
    feats = M.subject_features(x, info, bundle["templates"])
    X = pd.DataFrame([feats])[bundle["features"]]
    p = float(bundle["model"].predict_proba(X)[:, 1][0])
    sv = shap.TreeExplainer(bundle["model"])(X)
    return feats, p, sv


def show_result(res):
    st.markdown(facts_html(res["facts"]), unsafe_allow_html=True)
    p = res["p_display"] if res["p_display"] is not None else res["p_final"]
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        call = "Autistic-like pattern" if p >= 0.5 else "Typically developing pattern"
        st.markdown(f'<div class="verdict">{p:.1%}</div>'
                    f'<div class="verdict-label">probability of an autistic-like EEG pattern</div>'
                    f'{scale_html(p)}<div class="call">{call}</div>'
                    f'<div class="note">{res["note"]}</div>', unsafe_allow_html=True)
    with right:
        st.pyplot(res["fig_seq"], clear_figure=False)
    st.markdown("### What drove the prediction")
    st.caption(f"SHAP contributions from the final model, trained on all 97 children, which gives "
               f"{res['p_final']:.1%} for this recording. Rose bars push toward autistic, blue toward typically "
               f"developing.")
    st.pyplot(res["fig_shap"], clear_figure=False)
    with st.expander("All 57 microstate features for this recording"):
        tbl = pd.DataFrame({"feature": [pretty(k) for k in res["feats"]], "value": list(res["feats"].values())})
        st.dataframe(tbl, hide_index=True, use_container_width=True,
                     column_config={"value": st.column_config.NumberColumn(format="%.4f")})


def build_result(x, info, bundle, facts, p_display, note):
    feats, p_final, sv = analyse(x, info, bundle)
    return {"facts": facts, "p_display": p_display, "p_final": p_final, "note": note, "feats": feats,
            "fig_seq": plot_sequence(x, info["sfreq"], bundle["templates"]), "fig_shap": plot_contributions(sv[0])}


# ------------------------------------------------------------------ page
st.title("EEG Microstate Analyser")
st.markdown('<p class="lede">Cleans a resting-state EEG recording, splits it into four microstates and shows how '
            'a model trained on 97 children scores it.</p>'
            '<div class="notice"><b>Research prototype, not a diagnostic tool.</b> Trained on SFARI_EEG '
            '(OpenNeuro ds006780): children aged 8 to 13, eyes-open rest. Cross-validated AUC is close to chance.'
            '</div>', unsafe_allow_html=True)

if not (ROOT / "models" / "final_model.joblib").exists():
    st.error("No trained model found. Run scripts/05_features.py and scripts/06_train.py, then reload this page.")
    st.stop()
bundle = load_model()
oof, sib, parts = load_tables()

with st.sidebar:
    st.markdown('<div class="sb-title">Recording</div>', unsafe_allow_html=True)
    mode = st.radio("Source", ["Dataset child", "Upload a file"], horizontal=True, label_visibility="collapsed")
    if mode == "Dataset child":
        ids = list(oof.index) + list(sib.index)
        grp = {i: parts.loc[i, "group"] for i in ids}
        sub = st.selectbox("Child", ids, format_func=lambda i: f"{i}  ({grp[i]})")
        go = st.button("Analyse recording", type="primary", use_container_width=True)
        st.markdown('<p class="sb-small">Autistic and typically developing children show the cross-validated '
                    'probability. Siblings were never used in training.</p>', unsafe_allow_html=True)
    else:
        up = st.file_uploader("EEG file (.bdf, .edf, .set with .fdt, .fif)",
                              type=["bdf", "edf", "set", "fdt", "fif"], accept_multiple_files=True)
        line = st.radio("Mains frequency where it was recorded", ["50 Hz (India, UK, Europe)", "60 Hz (USA)"],
                        help="Used to remove power-line noise.")
        line_freq = 50 if line.startswith("50") else 60
        go = st.button("Clean and analyse", type="primary", use_container_width=True, disabled=not up)
        st.markdown('<p class="sb-small">Needs 10-20 style channel names (Fp1, Cz, Oz) or BioSemi labels, and at '
                    'least 60 s of usable rest. For .set files, upload the matching .fdt too. Cleaning takes '
                    '10 to 60 s.</p>', unsafe_allow_html=True)
    st.divider()
    R0 = json.loads((REP / "results.json").read_text()) if (REP / "results.json").exists() else None
    if R0:
        st.markdown(f'<p class="sb-small">Model: XGBoost on 57 features.<br>Cross-validated AUC '
                    f'{R0["model_comparison"]["XGBoost"]["auc"]:.2f}; sex-only baseline '
                    f'{R0["model_comparison"]["LR [sex_only]"]["auc"]:.2f}.</p>', unsafe_allow_html=True)

if go and mode == "Dataset child" and not (C.CLEAN / f"{sub}_task-{C.TASK}_clean-epo.fif").exists():
    st.session_state.pop("result", None)
    st.session_state["rejected"] = (sub, "its cleaned EEG is not on this computer (the dataset is 2.4 GB and is not "
                                    "stored on GitHub). Run scripts/01_download.py and scripts/02_preprocess.py once, "
                                    "or use \"Upload a file\" with the samples in data/outside/.", None)
elif go and mode == "Dataset child":
    with st.spinner(f"Loading {sub} and computing microstates"):
        x, info = M.load_subject(sub)
        qc = json.loads((C.QC / f"{sub}_qc.json").read_text())
        facts = [("Recorded group", GROUP_NAME.get(grp[sub], grp[sub])), ("Clean data", f"{qc['clean_seconds']:.0f} s"),
                 ("Bad channels", len(qc["bad_channels"])), ("ICA components removed", len(qc["ica_removed"]))]
        if sub in oof.index:
            res = build_result(x, info, bundle, facts, float(oof.loc[sub, "XGBoost"]),
                               "Cross-validated: the model that produced this number never saw this child.")
        else:
            res = build_result(x, info, bundle, facts, None,
                               "Sibling: this group was held out, so the final model never saw this child.")
        st.session_state["result"], st.session_state["title"] = res, sub
elif go:
    st.session_state.pop("result", None)
    tmp = Path(tempfile.mkdtemp())
    for f in up:
        (tmp / f.name).write_bytes(f.getbuffer())
    main_file = next((p for p in sorted(tmp.iterdir()) if p.suffix.lower() in (".bdf", ".edf", ".set", ".fif")), None)
    try:
        if main_file is None:
            raise ValueError("the upload has no .bdf, .edf, .set or .fif file")
        if main_file.suffix.lower() == ".set" and not list(tmp.glob("*.fdt")):
            raise ValueError("this .set file keeps its signal in a separate .fdt file; upload both together")
        with st.spinner("Cleaning: filtering, bad channels, ICA with ICLabel, epoching"):
            epochs, qc = prepare_upload(main_file, bundle["ch_names"], line_freq=line_freq)
        if epochs is None:
            why = {"too_little_clean_data":
                   f"only {qc.get('clean_seconds', 0):.0f} s of the recording was usable; at least "
                   f"{C.MIN_CLEAN_SECONDS:.0f} s is needed. {qc.get('epochs_total', 0) - qc.get('epochs_kept', 0)} of "
                   f"{qc.get('epochs_total', 0)} two-second segments still swung more than {C.EPOCH_PTP_UV:.0f} µV "
                   f"after artefact removal.",
                   "too_many_bad_channels":
                   f"{len(qc.get('bad_channels', []))} channels were flagged as bad, more than "
                   f"{C.MAX_BAD_CHANNEL_FRAC:.0%} of the cap."}.get(qc["status"], qc["status"])
            st.session_state["rejected"] = (main_file.name, why, qc)
        else:
            st.session_state.pop("rejected", None)
            facts = [("File", main_file.name), ("Clean data", f"{qc['clean_seconds']:.0f} s"),
                     ("Bad channels", len(qc["bad_channels"])),
                     ("Electrodes interpolated", f"{qc['channels_interpolated']} of 64")]
            res = build_result(epochs.get_data().astype(np.float32), epochs.info, bundle, facts, None,
                               "Outside recording, scored by the final model trained on 97 children aged 8 to 13 "
                               "with eyes open. Scores for adults or eyes-closed recordings are outside what the "
                               "model was trained on.")
            st.session_state["result"], st.session_state["title"] = res, main_file.name
    except Exception as e:  # shown to the user, who can fix the file
        st.session_state["rejected"] = (main_file.name if main_file else "upload", f"the file could not be read: {e}", None)

tab1, tab2, tab3 = st.tabs(["Analysis", "Model performance", "Method"])

with tab1:
    if go and "rejected" in st.session_state and "result" not in st.session_state:
        name, why, qc = st.session_state["rejected"]
        st.error(f"{name} was not analysed: {why}")
        if qc:
            with st.expander("Quality-control details"):
                st.json(qc)
    elif "result" in st.session_state:
        show_result(st.session_state["result"])
    else:
        st.markdown('<div class="empty"><b>No recording analysed yet.</b><br>Choose a child or upload a file in the '
                    'left panel, then select Analyse recording.</div>', unsafe_allow_html=True)

with tab2:
    if R0:
        names = {"LR": "Logistic regression", "SVM": "SVM (RBF)", "RF": "Random forest", "XGBoost": "XGBoost",
                 "LightGBM": "LightGBM", "LR [sex_only]": "Baseline: sex only",
                 "XGBoost [conventional]": "Baseline: band power",
                 "XGBoost [microstate+conventional]": "Microstates + band power"}
        mc = pd.DataFrame(R0["model_comparison"]).T
        mc = mc.loc[[k for k in names if k in mc.index]].rename(index=names)
        mc = mc[["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auc"]]
        mc.columns = ["Accuracy", "Balanced acc.", "Sensitivity", "Specificity", "F1", "AUC"]
        st.markdown("### Participant-level 5-fold cross-validation")
        st.caption("97 children; no child appears in both training and test folds.")
        st.dataframe(mc, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in mc.columns})
        pm = R0["permutation"]
        st.markdown(f"Permutation test ({pm['model']}, {pm['n_perm']} label shuffles): observed AUC "
                    f"{pm['auc_untuned']:.2f}, chance "
                    f"mean {pm['null_mean']:.2f}, 95th percentile {pm['null_95pct']:.2f}, p = {pm['p_value']:.2f}.")
        figs = [("fig_roc.png", "ROC curves, out-of-fold"), ("fig_confusion.png", "Confusion matrix, XGBoost"),
                ("fig_ablation.png", "Adding feature groups"),
                ("fig_siblings.png", "Probability by group, including held-out siblings"),
                ("fig_sheffield.png", "Sheffield adults: effect of the split"),
                ("fig_shap_beeswarm.png", "SHAP values on test children")]
        figs = [f for f in figs if (FIG / f[0]).exists()]
        for row in range(0, len(figs), 3):
            cols = st.columns(3, gap="large")
            for col, (fn, cap) in zip(cols, figs[row:row + 3]):
                col.image(str(FIG / fn), caption=cap, use_container_width=True)

with tab3:
    st.markdown("### Microstate templates")
    st.caption("Four topographies learned by modified K-means from 97 children.")
    st.pyplot(plot_maps(bundle["templates"], bundle["ch_names"]))
    st.markdown("### Processing steps")
    st.markdown("""
1. Notch filter at 60 Hz and harmonics, band-pass 1 to 100 Hz.
2. Find bad channels and interpolate them; re-reference to the average.
3. Extended-infomax ICA; remove eye, muscle, heart and line-noise components flagged by ICLabel.
4. Band-pass 1 to 45 Hz, resample to 256 Hz, cut 2-s epochs, drop epochs above 150 µV.
5. On a 2 to 20 Hz copy, assign every sample to the closest of the four templates, merging segments under 30 ms.
6. Compute 57 features: timing, transitions, complexity and power during each state.
7. Score with XGBoost and explain the score with SHAP.
""")
    st.markdown("### Avoiding leakage")
    st.markdown("Templates, scaling, tuning and feature selection were all fitted inside each training fold, and "
                "each child counts as one sample. Splitting by 2-s epoch instead raises child-level AUC from 0.52 "
                "to 0.69 on the same features.")
