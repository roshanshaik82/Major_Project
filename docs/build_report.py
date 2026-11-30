"""Builds the final-year project report: docs/output/project_report.docx (+ .pdf).
Tables of contents/figures are refreshed with LibreOffice (docs/update_fields.py)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from content import (ABL, BEST, DEMO, FIG, LEAK, MC, N_ASD, N_EXCL, N_RS, N_TD, PERM, QC, R, REFS, ROOT, STUDENT_EMAILS,  # noqa: E402
                     SEX, SH, SH_BEST_ACC, SH_EP, SH_MODEL_ACC, SHEF, STATS, TITLE, f2, sci,
                     AVSRT_P, EARLY_BEST, FUS, FUS_BEST, N_SINGLE, NESTED, TASK_BEST, TASK_NAMES, TASKR, TPERM)
from ieee_docx import bar, frac, m, nary, paren, sqrt, sub, subsup, sup, t, under  # noqa: E402
from report_docx import ReportDoc  # noqa: E402

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)
UI = FIG / "ui"

inc = QC[QC["included"]]
at = inc[inc.group.isin(["ASD", "TD"])]
sex_p = stats.chi2_contingency(pd.crosstab(at.group, at.sex))[1]
iq_p = stats.mannwhitneyu(at.loc[at.group == "ASD", "fsiq"].dropna(), at.loc[at.group == "TD", "fsiq"].dropna()).pvalue
feat_all = pd.read_csv(ROOT / "data/derivatives/features/features_all.csv")
dur = feat_all[[f"MS{k}_duration_ms" for k in range(1, 5)]].mean()
best = MC[BEST]
lw, ls, lp = LEAK["epoch_wise"], LEAK["subject_wise"], LEAK["pvalues"]
she, shs = SH_EP["epoch_wise"], SH_EP["subject_wise"]
sh_best = max(["LR", "RF", "XGBoost"], key=lambda k: SH[k]["auc"])
sh_b, sh_cap = SH[sh_best], SH["cap_only"]
top = STATS.iloc[0]
srs = R["srs2_vs_oof_probability"]

d = ReportDoc()
d.front_page_numbers()
C = WD_ALIGN_PARAGRAPH.CENTER

# =================================================================== cover page
d.centered(TITLE.upper(), 16, bold=True, after=18)
d.centered("A PROJECT REPORT", 13, bold=True, after=4)
d.centered("submitted in partial fulfilment of the requirements for the award of the degree of", 12, italic=True, after=4)
d.centered("BACHELOR OF TECHNOLOGY", 14, bold=True, after=2)
d.centered("in", 12, italic=True, after=2)
d.centered("[BRANCH / SPECIALISATION]", 13, bold=True, after=18)
d.centered("Submitted by", 12, italic=True, after=4)
for i, mail in enumerate(STUDENT_EMAILS, 1):
    d.centered(f"[Student Name {i}]  ([Roll Number])", 12, bold=True, after=0)
    d.centered(mail, 10, after=3)
d.centered("", after=10)
d.centered("Under the guidance of", 12, italic=True, after=4)
d.centered("[Guide Name], [Designation]", 12, bold=True, after=24)
d.centered("[COLLEGE LOGO]", 12, after=24)
d.centered("DEPARTMENT OF [DEPARTMENT NAME]", 13, bold=True, after=2)
d.centered("[COLLEGE NAME]", 13, bold=True, after=2)
d.centered("[Affiliated to / University Name], [City], India", 12, after=2)
d.centered("[Month Year]", 12, bold=True, after=2)

# =================================================================== certificate / declaration / acknowledgement
d.page_break()
d.front_heading("CERTIFICATE")
d.para(f"This is to certify that the project report entitled “{TITLE}” is a bonafide record of the work "
       "carried out by [Student Name 1] ([Roll Number]), [Student Name 2] ([Roll Number]), [Student Name 3] "
       "([Roll Number]) and [Student Name 4] ([Roll Number]) in partial fulfilment of the requirements for the award of the degree of Bachelor of Technology "
       "in [Branch] of [University Name] during the academic year [20XX–20XX].")
d.para("")
tbl = d.doc.add_table(rows=1, cols=2)
for cell, (who, role) in zip(tbl.rows[0].cells, [("[Guide Name]", "Project Guide"), ("[HOD Name]", "Head of the Department")]):
    for line, b in [("", False), ("", False), (who, True), (role, False), ("[Department], [College]", False)]:
        p = cell.add_paragraph(); d.run(p, line, bold=b)
d.para("")
d.para("Submitted for the project viva-voce examination held on ____________.", indent=False)
d.para("Internal Examiner \t\t\t\t\t\t External Examiner", indent=False)

d.page_break()
d.front_heading("DECLARATION")
d.para(f"We declare that the project report “{TITLE}” is our own work, carried out under the guidance of "
       "[Guide Name]. The experiments were run by us on publicly available datasets, every number in this report comes "
       "from those runs, and all sources are cited. This work has not been submitted for any other degree or diploma.")
d.para("")
d.para("Place: [City]\t\t\t\t\t\t\t[Student Name 1]", indent=False)
d.para("Date:\t\t\t\t\t\t\t\t[Student Name 2]", indent=False)
d.para("\t\t\t\t\t\t\t\t\t[Student Name 3]", indent=False)
d.para("\t\t\t\t\t\t\t\t\t[Student Name 4]", indent=False)

d.page_break()
d.front_heading("ACKNOWLEDGEMENT")
d.para("We thank our guide, [Guide Name], for supervision throughout the project, and [HOD Name], Head of the Department "
       "of [Department], for the facilities provided. We thank [Principal Name], Principal of [College Name].")
d.para("We also thank the teams who made their data public: Sophie Molholm, Theo Vanneau and John J. Foxe for the "
       "SFARI_EEG dataset, and Elizabeth Milne and colleagues at the University of Sheffield for the adult resting-state "
       "recordings. Without open data this project would not have been possible.")

d.page_break()
d.front_heading("ABSTRACT")
d.para(f"Autism spectrum disorder (ASD) is diagnosed through behavioural assessment, which needs trained clinicians "
       f"and takes time. EEG microstates, short periods of stable scalp topography lasting about 100 ms, have been "
       f"proposed as objective markers, and a 2026 study reported 80.87% accuracy in classifying autistic and non-autistic "
       f"adults from microstate features. This project rebuilt that kind of pipeline and asked whether the accuracy "
       f"holds when the same person is never in both the training and the test set.")
d.para(f"The system cleans resting-state EEG with filtering, bad-channel interpolation and ICA with ICLabel, learns four "
       f"microstate templates by modified K-means inside each training fold, and computes 57 features per participant. "
       f"Five classifiers (logistic regression, SVM, random forest, XGBoost, LightGBM) were evaluated with "
       f"participant-level 5-fold cross-validation on {N_ASD} autistic and {N_TD} typically developing children from "
       f"the SFARI_EEG dataset, and on the 56 Sheffield adults used by the earlier study. A Streamlit interface lets a "
       f"user load a recording, see the cleaning results, the microstate sequence, the model's prediction and a SHAP "
       f"explanation.")
d.para(f"In children the best model reached AUC {f2(best['auc'])} (permutation p = {PERM['p_value']:.2f}), below a "
       f"baseline that only used the child's sex (AUC {f2(SEX['auc'])}). On the Sheffield adults the best "
       f"participant-level accuracy was {100 * SH_BEST_ACC:.1f}%, against {100 * she['child_accuracy']:.1f}% "
       f"when 2-s epochs were split instead of people, and a model that only knew the EEG cap type reached "
       f"{100 * sh_cap['accuracy']:.1f}%. One feature, theta power during microstate MS4, differed between autistic "
       f"and non-autistic children after correction for multiple tests. The project shows that the reported accuracy "
       f"depends on how the data are split, and that microstate features alone do not classify individuals.")
p = d.para("", indent=False)
d.run(p, "Keywords: ", bold=True)
d.run(p, "autism spectrum disorder, EEG microstates, data leakage, cross-validation, explainable machine learning, "
      "resting-state EEG")

d.toc()
d.list_of("LIST OF FIGURES", "Figure")
d.list_of("LIST OF TABLES", "Table")
d.page_break()
d.front_heading("LIST OF ABBREVIATIONS")
d.table(["Abbreviation", "Meaning"], [
    ["ASD", "Autism spectrum disorder"], ["TD", "Typically developing"], ["EEG", "Electroencephalography"],
    ["GFP", "Global field power"], ["GEV", "Global explained variance"], ["ICA", "Independent component analysis"],
    ["CV", "Cross-validation"], ["AUC", "Area under the ROC curve"], ["ROC", "Receiver operating characteristic"],
    ["SHAP", "SHapley Additive exPlanations"], ["FDR", "False discovery rate"], ["LR", "Logistic regression"],
    ["SVM", "Support vector machine"], ["RF", "Random forest"], ["SRS-2", "Social Responsiveness Scale, 2nd ed."],
    ["ADOS-2", "Autism Diagnostic Observation Schedule, 2nd ed."], ["CMS", "Common mode sense (BioSemi reference electrode)"],
], None, widths_mm=[35, 100])

# =================================================================== main matter
d.page_numbers()

# ---------------- Chapter 1
d.chapter("Introduction")
d.section("Background")
d.para("Autism spectrum disorder (ASD) affects social communication and comes with restricted or repetitive behaviour. "
       "It is diagnosed by clinicians who observe the child, interview the parents and score structured instruments "
       "such as the ADOS-2 [1]. The assessment takes hours, needs specialists and is affected by the clinician's "
       "judgement, so families in many regions wait months for an answer.")
d.para("EEG records the brain's electrical activity from the scalp. It is cheap compared with MRI, portable, and has "
       "millisecond time resolution, which makes it a common candidate for an objective marker that could support the "
       "behavioural assessment [11], [12]. One way to summarise resting EEG is microstate analysis: the scalp potential "
       "field stays in one of a few stable configurations for about 60 to 120 ms before switching [2], [3]. The "
       "durations, frequencies and transition patterns of these states describe how large-scale brain networks "
       "take turns.")
d.section("Motivation")
d.para("In February 2026, Kuriyakose and M. [6] reported that XGBoost trained on about 80 microstate features "
       "separated 28 autistic and 28 non-autistic adults with 80.87% accuracy, and used SHAP to name candidate "
       "biomarkers. The same paper lists Mann-Whitney p-values as small as 1.04×10^-277^ from those 56 people. A "
       "rank test on 28 values per group cannot give a p-value that small, which suggests every 2-s epoch was treated "
       "as a separate sample. If the training and test sets were built the same way, epochs from one person were in "
       "both, and the model could have learned to recognise people rather than autism. This project started as an "
       "attempt to reproduce that paper and turned into a test of this question.")
d.section("Problem Statement")
d.para("Given resting-state EEG from autistic and non-autistic participants, determine whether microstate features can "
       "classify a person who was never seen during training, and measure how much evaluating at the epoch level "
       "changes the reported accuracy.")
d.section("Objectives")
d.numbered([
    "Build a reproducible EEG cleaning and microstate feature pipeline in Python.",
    "Evaluate five classifiers with participant-level cross-validation, fitting every step inside the training fold.",
    "Compare against simple baselines (sex only, cap type only, conventional band power) and a permutation test.",
    "Reproduce the epoch-level protocol on the same data to measure its effect.",
    "Replicate the analysis on the Sheffield recordings used in [6].",
    "Provide a user interface to run and inspect the analysis for one recording.",
])
d.section("Scope")
d.para("The project covers resting-state EEG only, with four microstates and two public datasets. It is a research "
       "prototype. It does not diagnose ASD and was not tested in a clinical setting.")
d.section("Organisation of the Report")
d.para("Chapter 2 reviews the literature. Chapter 3 lists the requirements. Chapter 4 describes the system design and "
       "Chapter 5 the methods and implementation. Chapter 6 covers testing, Chapter 7 the results and Chapter 8 the "
       "conclusions. Appendix A is the user manual for the interface and Appendix B explains how to run the code.")

# ---------------- Chapter 2
d.chapter("Literature Survey")
d.section("EEG Microstates")
d.para("Lehmann et al. [3] introduced microstates in 1987 by segmenting alpha-band map series into periods of stable "
       "topography. Pascual-Marqui et al. [4] described the modified K-means algorithm that clusters maps while "
       "ignoring polarity, which most later studies use. Koenig et al. [5] published normative microstate values "
       "across development, and Michel and Koenig [2] reviewed the method and its link to resting-state networks.")
d.section("Microstates in ASD")
d.para("D'Croz-Baron et al. [7] analysed resting microstates in young adults with ASD. Takarae et al. [8] reported "
       "atypical resting-state network activity in children and adolescents, and Bochet et al. [9] found altered "
       "temporal dynamics of large-scale networks in young autistic children. Das et al. [10] reviewed these studies.")
d.section("EEG-Based Classification of ASD")
d.para("Bosl et al. [11] used EEG complexity to separate infants at high and low familial risk of ASD. Wang et al. "
       "[12] reviewed resting-state EEG differences in ASD. Milne et al. [13] compared categorical and dimensional "
       "analyses of resting EEG in autistic adults. Dede et al. [14] pooled 776 participants from five studies and "
       "found few resting-state differences that held up, which they describe in the title as sparse findings.")
d.section("Base Paper: Kuriyakose and M. (2026)")
d.para("The base paper [6] used the Sheffield dataset (28 ASD, 28 controls, 18 to 68 years). Its pipeline filtered "
       "at 1 to 45 Hz, re-referenced to the average, resampled to 128 Hz, cut 2-s epochs with 50% overlap, filled "
       "missing channels with zero-valued signals, fitted four microstate templates on GFP-peak maps pooled across all "
       "subjects, and extracted 35 temporal, 20 spectral, 15 complexity and 10 higher-order features. One of the "
       "higher-order features, cross-frequency coupling, is described in the paper as a random number drawn from "
       "U(0,1). XGBoost with 10-fold cross-validation reached 80.87%, and retraining on the top 20 SHAP features "
       "gave 80.34%.")
d.table(["Aspect", "Base paper [6]", "Issue"], [
    ["Validation unit", "2-s epochs (inferred from p-values)", "Same person in train and test"],
    ["Microstate templates", "Fitted on all subjects", "Test data shape the features"],
    ["SHAP top-20 selection", "Whole dataset (appears)", "Test labels guide selection"],
    ["Missing channels", "Zero-filled", "Flat channels mark recordings"],
    ["Cross-frequency coupling", "Random U(0,1) value", "Not a measurement"],
    ["p-values", "Down to 10^-277^", "Epochs counted as samples"],
    ["Baselines", "None", "No reference point for 80%"],
], "Review of the base paper's protocol", widths_mm=[38, 52, 50])
d.section("Data Leakage in Machine-Learning Research")
d.para("Kapoor and Narayanan [15] catalogued leakage in machine-learning-based science and showed how it produces "
       "results that do not replicate; lack of independence between training and test samples is one of the main "
       "types. Varoquaux [16] showed that with around 100 samples, cross-validation accuracy has error bars of about "
       "10 percentage points even when done correctly.")
d.section("Research Gap")
d.para("No published microstate classifier for ASD that we found reports participant-level validation together "
       "with a replication on independent data and on the original data. This project fills that gap.")

# ---------------- Chapter 3
d.chapter("System Requirements and Analysis")
d.section("Hardware Requirements")
d.table(["Component", "Used in this project", "Minimum"], [
    ["Processor", "Intel Core i7-12650H, 16 threads", "4 cores"],
    ["RAM", "38 GB", "16 GB"],
    ["Storage", "~8 GB for data and outputs", "15 GB free"],
    ["GPU", "RTX 4050 (not needed)", "None"],
], "Hardware requirements", widths_mm=[32, 62, 40])
d.section("Software Requirements")
d.table(["Software", "Version", "Purpose"], [
    ["Python", "3.11.18", "Language"], ["MNE-Python", "1.13.2", "EEG loading, filtering, ICA, montages"],
    ["mne-icalabel", "0.10.0", "Automatic ICA component labelling"], ["scikit-learn", "1.9.1", "Models, cross-validation"],
    ["XGBoost / LightGBM", "3.2.0 / 4.7.0", "Gradient boosting"], ["SHAP", "0.51.0", "Model explanations"],
    ["Streamlit", "1.x", "User interface"], ["pandas, NumPy, SciPy", "3.1 / 2.4 / 1.17", "Data handling, statistics"],
    ["LibreOffice", "system", "Converting reports to PDF"],
], "Software requirements", widths_mm=[40, 30, 66])
d.section("Functional Requirements")
d.bullets([
    "Download the resting-state part of the public datasets and resume if interrupted.",
    "Clean each recording and write a quality-control record.",
    "Compute microstate templates and features without using test participants.",
    "Train and evaluate classifiers with participant-level folds and report standard metrics.",
    "Let a user analyse one recording through a web interface and see an explanation.",
])
d.section("Non-Functional Requirements")
d.bullets([
    "Reproducibility: fixed random seed (42), all settings in one configuration file.",
    "Honesty of reporting: every number in the paper and report is read from result files.",
    "Privacy: only public, de-identified data; the interface runs on localhost.",
    "Usability: the interface needs no programming knowledge.",
])
d.section("Feasibility")
d.para("Both datasets are free to download (CC0 and CC BY 4.0), all software is open source, and the full pipeline "
       "runs on a laptop in about two hours, so the project is technically and economically feasible.")

# ---------------- Chapter 4
d.chapter("System Design")
d.section("System Architecture")
d.para("Fig. 4.1 shows the processing pipeline. Data flow from the raw recordings through cleaning, microstate "
       "segmentation and feature extraction to model training and evaluation. The same cleaning and feature code is "
       "used by the user interface.")
d.figure(FIG / "fig_pipeline.png", "System architecture and data flow", width_mm=105)
d.section("Module Design")
d.table(["Module / file", "Responsibility"], [
    ["`config.py`", "All paths and parameters (filters, thresholds, seed)"],
    ["`01_download.py`", "Fetches SFARI resting-state files from OpenNeuro S3, resumable"],
    ["`preprocessing.py`, `02_preprocess.py`", "Cleaning protocol, per-child QC records"],
    ["`03_qc_report.py`", "Inclusion decisions and confound tests"],
    ["`04_make_splits.py`", "Participant-level folds stratified by group and sex"],
    ["`microstates.py`, `05_features.py`", "Modified K-means, backfitting, 57 features, per-fold templates"],
    ["`06_train.py`", "Models, baselines, ablation, SHAP, permutation test, statistics, figures"],
    ["`07_leakage_demo.py`", "Epoch-wise versus participant-wise comparison"],
    ["`08_sheffield.py`", "Replication on the Sheffield adult dataset"],
    ["`10_download_tasks.py`", "First 180 s of the five SFARI task recordings (truncated BDF download)"],
    ["`11_preprocess_tasks.py`, `12_features_tasks.py`", "Same cleaning and per-fold templates for each task"],
    ["`13_train_tasks.py`", "Each paradigm alone, early and late fusion, permutation test"],
    ["`14_nested_selection.py`", "Paradigm and model chosen inside each training fold"],
    ["`app/streamlit_app.py`", "User interface"],
], "Modules of the system", widths_mm=[58, 78])
d.section("Data Design")
d.para("Raw data are stored in BIDS layout under `data/raw/`. Cleaned epochs are saved as one MNE `.fif` file per "
       "participant under `data/derivatives/clean/`, with a JSON quality record per participant. Features are CSV "
       "tables with one row per participant and one file per fold. The fold assignment is a single JSON file that "
       "every experiment reads, so all results use identical splits.")
d.section("User Interface Design")
d.para("The interface uses a white theme with one accent colour (teal) and the Public Sans typeface. A left panel "
       "holds the input: choose a child from the dataset or upload an EEG file, then select *Analyse recording*. The "
       "main area has three tabs. *Analysis* shows the recording's quality-control numbers, the predicted probability "
       "on a scale from typically developing (0) to autistic (1) with the 0.5 threshold marked, the first 4 s of the "
       "microstate sequence, and a chart of the ten features that moved the prediction most. *Model performance* "
       "shows the cross-validation table, the permutation test and the result figures. *Method* shows the four "
       "microstate maps and the processing steps. A line under the title states that the tool is a research "
       "prototype and not a diagnostic tool.")

# ---------------- Chapter 5
d.chapter("Methodology and Implementation")
d.section("Datasets")
d.para(f"SFARI_EEG [17] (OpenNeuro ds006780 v1.0.0, CC0) contains 64-channel BioSemi recordings at 512 Hz from children "
       f"aged 8 to 13. Resting state was recorded with eyes open in up to six 1-min blocks across two days. {N_RS} "
       f"children had resting data (63 ASD, 40 TD, 26 siblings); 5.34 GB were downloaded. The Sheffield dataset [23] "
       f"has 150 s of eyes-closed rest from 28 autistic and 28 non-autistic adults. Its files have 47 to 63 channels, "
       f"Cz is missing from all of them, and nine files (all controls) use BioSemi-128 channel labels. Group labels "
       f"were read from the `setname` field inside each EEGLAB file (`ASD..` or `P..`).")
d.section("Preprocessing")
d.para("Each recording passes through these steps, implemented in `preprocessing.py`:")
d.numbered([
    "Keep the 64 EEG channels and attach the BioSemi-64 electrode positions.",
    "Notch filter at the mains frequency and harmonics (60 Hz SFARI, 50 Hz Sheffield); band-pass 1 to 100 Hz.",
    "Detect bad channels on a median-referenced copy (robust z of log-variance and neighbour correlation, threshold "
    "3.5); interpolate them with spherical splines.",
    "Re-reference to the average; fit extended-infomax ICA (20 components).",
    "Remove components that ICLabel [19] labels eye, muscle, heart, line noise or channel noise with probability "
    "≥ 0.70.",
    "Band-pass 1 to 45 Hz, resample to 256 Hz, cut 2-s epochs, drop epochs above 150 µV peak-to-peak.",
    "Exclude participants with less than 60 s of clean data.",
])
d.para("The bad-channel detector needed one correction during development. BioSemi data are recorded relative to the "
       "CMS electrode, which sits next to P1 and Pz, so those channels look almost flat before re-referencing. The "
       "first version flagged P1 and Pz in two of three test children. Computing the statistics after subtracting the "
       "median across channels fixed it; afterwards only edge channels such as Fp1, F7, T7 and P9 were flagged.")
d.section("Microstate Segmentation")
d.para("Segmentation uses a 2 to 20 Hz copy of the data [2]. Global field power is")
d.equation(m(t("GFP"), paren("t"), "=", sqrt(m(frac("1", "N"), nary("∑", "i=1", "N",
           sup(paren(m(sub("V", "i"), paren("t"), "−", bar("V"), paren("t"))), "2"))))))
d.para("Up to 1,500 unit-norm maps at GFP peaks were taken per participant. Modified K-means [4] with K = 4 and 20 "
       "restarts finds templates that maximise the global explained variance")
d.equation(m(t("GEV"), "=", frac(nary("∑", "t", "", sup(paren(m(t("GFP"), paren("t"), "·",
           paren(t("corr"), "|", "|"))), "2")), nary("∑", "t", "", m(t("GFP"), sup(paren("t"), "2"))))))
d.para("Each sample is assigned to the template with the highest absolute spatial correlation,")
d.equation(m(sub("L", "t"), "=", under("arg max", "k"), frac(paren(m(sup(sub("a", "k"), "⊤"), sub("v", "t")),
           "|", "|"), paren(sub("v", "t"), "‖", "‖"))))
d.para("and segments shorter than 30 ms are merged into the preceding one. The core of the clustering code is:")
d.code('''
# X: unit-norm maps at GFP peaks
for _ in range(max_iter):
    corr = X @ maps.T
    lab = np.abs(corr).argmax(1)    # ignore polarity
    for j in range(k):
        Xj = X[lab == j]
        _, v = np.linalg.eigh(Xj.T @ Xj)
        maps[j] = v[:, -1]          # top eigenvector
''')
d.para("Templates are fitted only on training participants in each fold, then matched to a reference set with the "
       "Hungarian algorithm so that state names agree across folds.")
d.section("Feature Extraction")
d.para("57 features per participant are computed in `microstates.subject_features()`: coverage, mean duration, "
       "occurrence and GEV per state (16 temporal); 12 transition probabilities plus transition and 3-gram entropy "
       "(14 transition); switching rate, Lempel-Ziv complexity [20], total GEV and per-state dwell entropy "
       "(7 complexity); and state-specific relative power in five bands (20 spectral). Coverage is")
d.equation(m(sub("C", "k"), "=", frac("1", "T"), nary("∑", "t=1", "T", m("δ", paren(m(sub("L", "t"), "=", "k"))))))
d.para("and the state-specific power of band b during state k is")
d.equation(m(subsup("R", "k", "b"), "=", t("log"), paren(frac(m(sub(t("mean"), m(sub("L", "t"), "=", "k")), sub("P", "b"),
           paren("t")), m(sub(t("mean"), "t"), sub("P", "b"), paren("t"))))))
d.para("where P~b~(t) is the band-limited Hilbert envelope averaged over electrodes.")
d.section("Classification")
d.para("Five classifiers were trained: logistic regression, RBF SVM, random forest, XGBoost [21] and LightGBM. Hyper-"
       "parameters were tuned by inner 3-fold grid search on AUC, inside the outer 5-fold participant-level loop. "
       "Folds were stratified by group and sex. Baselines were run through the same loop. SHAP [24] values were "
       "computed on test children only, and the SHAP top-20 experiment selected features inside each training fold.")
d.section("Statistical Analysis")
d.para("Each feature was compared between groups with the Mann-Whitney U test on one value per participant, with "
       "Cohen's d and Cliff's delta as effect sizes and Benjamini-Hochberg correction for 57 tests [22]. A 200-run "
       "label permutation test estimated the AUC expected by chance.")
d.section("User Interface Implementation")
d.para("The interface (`app/streamlit_app.py`) loads the saved final model and reuses `clean_raw()` and "
       "`subject_features()`, so an uploaded file goes through exactly the same steps as the training data. For "
       "children in the dataset it shows the cross-validated probability, computed by a model that never saw that "
       "child; for uploads it uses the final model trained on all 97 children.")

# ---------------- Chapter 6
d.chapter("Testing")
d.section("Testing Strategy")
d.para("Testing combined checks of intermediate values against known ranges from the literature, assertions in the "
       "code, and end-to-end runs of the interface with a headless browser.")
d.section("Test Cases")
d.table(["ID", "Test", "Expected", "Result"], [
    ["T1", "Download file count and size", "3,522 files, 5.34 GB", "Pass after one retry of 2 files"],
    ["T2", "Group labels in Sheffield files", "28 ASD, 28 control", "Pass (file 23 labelled P51, control)"],
    ["T3", "Bad channels on 3 test children", "Edge channels, not P1/Pz", "Fail, fixed by median reference"],
    ["T4", "Microstate mean duration", "60 to 120 ms [2]", f"Fail at 33 ms, then {dur.min():.0f} to {dur.max():.0f} ms after fix"],
    ["T5", "Template stability across folds", "|r| > 0.95", "Pass, |r| ≥ 0.987"],
    ["T6", "No participant in train and test", "Assertion holds", "Pass"],
    ["T7", "Sex-only baseline runs", "AUC above 0.5", f"Pass, {f2(SEX['auc'])}"],
    ["T8", "UI: pick child, analyse", "Probability, sequence, SHAP shown", "Pass"],
    ["T9", "UI: all three tabs render", "No errors", "Pass"],
    ["T10", "Sheffield channel projection", "64 channels incl. Cz", "Pass after explicit spline method"],
    ["T11", "UI upload: Sheffield .set + .fdt (adult, 50 Hz)", "Cleaned and scored", "Pass, 160 s clean"],
    ["T12", "UI upload: Sheffield file on 128-label cap", "Cleaned and scored", "Fail, fixed by name threshold"],
    ["T13", "UI upload: EEGBCI .edf (160 Hz, 1 min)", "Rejected with reason", "Pass, 30 of 30 epochs > 150 \u00b5V"],
    ["T14", "UI upload: .set without its .fdt", "Clear error message", "Pass"],
], "Test cases and results", widths_mm=[10, 48, 38, 40], size=10)
d.section("Defects Found and Fixed")
d.bullets([
    "Bad-channel detector flagged channels near the BioSemi CMS electrode; fixed by computing statistics on a "
    "median-referenced copy (T3).",
    "Microstates lasted 33 ms on 1 to 45 Hz data; fixed by segmenting a 2 to 20 Hz copy with 30 ms smoothing (T4).",
    "A shell loop that waited for feature extraction matched its own command line and never finished; replaced by "
    "running the training script directly.",
    "MNE's `interpolate_to` failed for epochs unless the method was named explicitly; fixed with `method=\"spline\"` (T10).",
    "The upload loader required 64 BioSemi-128 labels, but the Sheffield 128-cap files keep only 47 to 63 electrodes, "
    "so they were refused; the threshold is now 32 matched channels (T12). The 1 to 100 Hz filter is also capped "
    "below the Nyquist frequency so 160 Hz files such as EEGBCI can be cleaned (T13).",
])
d.section("User Interface Testing")
d.para("The interface was driven by a headless Chrome browser using Playwright: it opened the page, selected a child, "
       "pressed Analyse recording, waited for the explanation chart, and opened each tab. Fig. 6.1 shows the result screen for a TD "
       "child. The model gave this child a 62.9% probability of an ASD-like pattern, a wrong call that is consistent "
       "with the near-chance performance in Chapter 7. The SHAP panel explains the final model, which was trained on "
       "all 97 children including this one, and it gives the same child 5.6%. A model that has seen a child is "
       "confident about that child; this is the reason the interface shows the cross-validated number as the main "
       "result.")
d.figure(UI / "ui_result.png", "Interface result screen for one child (sub-10025, TD)", width_mm=150)
d.para("Uploads were tested with recordings the model never saw (T11 to T14), using the same browser script. "
       "Sheffield file 10, from an autistic adult, was cleaned in about 8 s and scored 96.6% (Fig. 6.2). A Sheffield "
       "control on the same cap scored 94.2% and a control on the 128-label cap 18.0%. These scores carry no "
       "diagnostic meaning: the model was trained on children with eyes open and these are adults with eyes closed. "
       "A one-minute PhysioNet EEGBCI recording was rejected with the reason shown (Fig. 6.3).")
d.figure(UI / "ui_upload_ok.png", "Upload of an outside recording (Sheffield file 10, autistic adult)", width_mm=140)
d.figure(UI / "ui_upload_rejected.png", "Rejected upload with the reason given (PhysioNet EEGBCI, 1 min)", width_mm=140)

# ---------------- Chapter 7
T_FIG = ROOT / "reports" / "figures" / "tasks_auc.png"
d.chapter("Results and Discussion")
d.section("Data Quality")
d.para(f"Of {N_RS} SFARI children, {N_EXCL} had less than 60 s of clean EEG and were excluded. Table 7.1 describes "
       f"the rest. The ASD group had more boys (χ² p = {sex_p:.3f}) and a lower IQ (p = {iq_p:.3f}); age, "
       f"clean duration, bad channels and removed components did not differ.")
d.table(["", "ASD", "TD", "Sibling"], [
    ["n (male/female)"] + [f"{DEMO[g]['n']} ({DEMO[g]['m']}/{DEMO[g]['f']})" for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Age, years"] + [DEMO[g]["age"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Full-scale IQ"] + [DEMO[g]["iq"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Clean EEG, s"] + [DEMO[g]["clean"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Bad channels"] + [DEMO[g]["bad"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["ICA components removed"] + [DEMO[g]["ica"] for g in ["ASD", "TD", "ASD SIBLING"]],
], "SFARI participants after quality control (mean ± SD)", widths_mm=[46, 30, 30, 30])
d.section("Microstate Templates")
d.para(f"The four templates (Fig. 7.1) explained 51.6% of the variance at GFP peaks. Mean durations were "
       f"{dur.min():.0f} to {dur.max():.0f} ms, in the expected range.")
d.figure(FIG / "fig_microstate_maps.png", "Microstate templates MS1 to MS4 from 97 children")
d.section("Classification Performance")
rows = []
for k, lab in [("LR", "LR"), ("SVM", "SVM"), ("RF", "RF"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"),
               ("LR [sex_only]", "Sex only (LR)"), ("XGBoost [conventional]", "Band power (XGBoost)"),
               ("XGBoost [microstate+conventional]", "Microstate + band power")]:
    v = MC[k]
    rows.append([lab] + [f"{v[c]:.2f}" for c in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auc"]])
d.table(["Model", "Acc", "bAcc", "Sens", "Spec", "F1", "AUC"], rows,
        "Participant-level 5-fold cross-validation on SFARI", widths_mm=[46, 15, 15, 15, 15, 15, 15])
d.para(f"The best microstate model was {BEST} with AUC {f2(best['auc'])}. The permutation test put the chance level "
       f"at a mean AUC of {f2(PERM['null_mean'])} with a 95th percentile of {f2(PERM['null_95pct'])}, giving "
       f"p = {PERM['p_value']:.2f}. A baseline using only the child's sex scored AUC {f2(SEX['auc'])}, higher than "
       f"any EEG model, because the TD group is 50% girls and the ASD group 23%.")
d.figure(FIG / "fig_roc.png", "Out-of-fold ROC curves (AUC in brackets)", width_mm=105)
d.figure(FIG / "fig_confusion.png", "Confusion matrix of XGBoost (out-of-fold, threshold 0.5)", width_mm=80)
d.section("Ablation Study")
d.para(f"Adding feature groups one at a time (Fig. 7.4) did not raise AUC step by step: temporal features alone gave "
       f"{f2(ABL['temporal']['auc'])}, all four groups {f2(ABL[list(ABL)[-1]]['auc'])}. Selecting the SHAP top 20 "
       f"inside each training fold gave {f2(R['shap_top20_infold']['auc'])}.")
d.figure(FIG / "fig_ablation.png", "Cumulative feature-group ablation (T temporal, Tr transition, Cx complexity)", width_mm=105)
d.section("Effect of Epoch-Level Splitting")
d.table(["Dataset and split", "Epoch Acc", "Epoch AUC", "Person AUC"], [
    ["SFARI, epoch-wise", f2(lw["epoch_accuracy"]), f2(lw["epoch_auc"]), f2(lw["child_auc"])],
    ["SFARI, participant-wise", f2(ls["epoch_accuracy"]), f2(ls["epoch_auc"]), f2(ls["child_auc"])],
    ["Sheffield, epoch-wise", f2(she["epoch_accuracy"]), f2(she["epoch_auc"]), f2(she["child_auc"])],
    ["Sheffield, participant-wise", f2(shs["epoch_accuracy"]), f2(shs["epoch_auc"]), f2(shs["child_auc"])],
], "Identical features and model, two ways of splitting", widths_mm=[56, 26, 26, 26])
d.para(f"Only the split changes between the rows of Table 7.3. With epochs counted as samples, {lp['n_p_below_0.05_epoch_level']} "
       f"of {lp['n_features']} SFARI features had p < 0.05 and the smallest p was {sci(lp['min_p_epoch_level'])}; with "
       f"one value per child, {lp['n_p_below_0.05_child_level']} features had p < 0.05 and the smallest was "
       f"{lp['min_p_child_level']:.3f}.")
d.figure(FIG / "fig_leakage.png", "SFARI: epoch-wise versus participant-wise splitting", width_mm=105)
d.section("Replication on the Sheffield Dataset")
d.table(["Model", "Acc", "bAcc", "Sens", "Spec", "AUC"],
        [[k if k != "cap_only" else "Cap type only"] + [f2(SH[k][c]) for c in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "auc"]]
         for k in ["LR", "RF", "XGBoost", "cap_only"]],
        "Participant-level 5-fold cross-validation on Sheffield adults", widths_mm=[40, 19, 19, 19, 19, 19])
d.para(f"On the recordings used in [6], per-participant features gave {100 * min(SH_MODEL_ACC):.1f}% to "
       f"{100 * max(SH_MODEL_ACC):.1f}% accuracy, and the per-epoch model evaluated participant-wise gave "
       f"{100 * shs['child_accuracy']:.1f}%; with epoch-wise folds the same model reached {100 * she['child_accuracy']:.1f}%. A model given only the cap type reached {100 * sh_cap['accuracy']:.1f}%, because all nine "
       f"BioSemi-128 files are controls.")
d.figure(FIG / "fig_sheffield.png", "Sheffield: leaky versus participant-level evaluation and the cap-type baseline", width_mm=105)
d.section("Combining the SFARI Paradigms")
fb, eb, av = FUS[FUS_BEST], FUS[EARLY_BEST], TASKR["single"]["XGBoost|AVSRT|ms"]
n_avsrt = sum(c.startswith("AVSRT") for c in NESTED["chosen_per_fold"])
d.para("To see whether more data per child would help, the five seated task paradigms of SFARI were added: auditory "
       "steady-state clicks (ASSR), audiovisual reaction time (AVSRT), intersensory attention (Beep-Flash), face "
       "processing (FAST) and illusory contours (IC). The Motor task was left out because it is recorded while "
       "walking. OpenNeuro served about 0.3 MB/s per connection and the full files total about 60 GB, so only the "
       "first 180 s of run 1 of each task were downloaded; BDF stores fixed-size records, so the start of each file "
       "plus a corrected header is still a valid recording. Each task went through the same cleaning protocol, was "
       "treated as continuous task-state EEG, and received its own microstate templates inside each training fold. "
       "The same five folds, models and nested tuning were used.")
fmt = lambda r: [f"{100 * r['accuracy']:.1f}%", f2(r["balanced_accuracy"]), f2(r["sensitivity"]), f2(r["specificity"]), f2(r["auc"])]
rows = [[TASK_NAMES[t], str(TASKR["single"][k]["n"]), k.split("|")[0] + (" + BP" if k.endswith("ms+bp") else "")]
        + fmt(TASKR["single"][k]) for t, k in TASK_BEST.items()]
rows += [["Early fusion (all features)", str(eb["n"]), EARLY_BEST.split("|")[0] + (" + BP" if EARLY_BEST.endswith("ms+bp") else "")] + fmt(eb),
         ["Late fusion (mean probability)", str(fb["n"]), FUS_BEST.split("|")[0]] + fmt(fb),
         ["Best task chosen inside folds", str(NESTED["n"]), "varies"] + fmt(NESTED),
         ["Sex only", str(TASKR["sex_only"]["n"]), "LR"] + fmt(TASKR["sex_only"])]
d.table(["Input", "n", "Model", "Acc", "bAcc", "Sens", "Spec", "AUC"], rows,
        "Each paradigm alone (best of three models and two feature sets) and combined; BP = band power",
        widths_mm=[44, 9, 22, 14, 12, 12, 12, 12])
d.para(f"Combining did not help. Averaging one XGBoost model per paradigm gave {100 * fb['accuracy']:.1f}% accuracy "
       f"(AUC {f2(fb['auc'])}, permutation p = {TPERM['p_value']:.2f}), about the same as rest alone, and putting all "
       f"features into one model did worse ({100 * eb['accuracy']:.1f}%), as expected with over 300 features for "
       f"{N_ASD + N_TD} children. The audiovisual reaction-time task alone reached {100 * av['accuracy']:.1f}% "
       f"(AUC {f2(av['auc'])}) with balanced sensitivity and specificity, and its own permutation test gave "
       f"p = {AVSRT_P['p_value']:.3f}. That result was, however, the best of {N_SINGLE} configurations and was chosen "
       f"after the test folds had been scored. To get a fair figure, the choice of paradigm, model and feature set "
       f"was moved inside each training fold and made by inner cross-validation. AVSRT was chosen in {n_avsrt} of 5 "
       f"folds and the accuracy on untouched test children was {100 * NESTED['accuracy']:.1f}% (AUC "
       f"{f2(NESTED['auc'])}). The 70% figure is therefore a product of picking the winner after the fact, the same "
       f"kind of optimism as epoch-wise splitting, and it is not claimed as a result of this project.")
d.figure(T_FIG, "Best AUC per paradigm, the two fusion methods, and the task chosen fairly inside each training fold (red); dashed line: sex-only baseline", width_mm=120)

d.section("Feature-Level Findings")
d.para(f"{R['n_features_p05_uncorrected']} of 57 features had p < 0.05 before correction and {R['n_features_fdr05']} "
       f"after FDR correction: MS4 theta relative power, higher in autistic children (Cohen's d = {top['cohens_d']:.2f}, "
       f"Cliff's delta = {top['cliffs_delta']:.2f}, q = {top['p_fdr']:.3f}). It was also the top SHAP feature. "
       f"Model probabilities did not correlate with SRS-2 scores (ρ = {srs['spearman_rho']:.2f}, p = {srs['p']:.2f}).")
d.figure(FIG / "fig_shap_beeswarm.png", "SHAP values of XGBoost on test-fold children", width_mm=110)
d.figure(FIG / "fig_top_features.png", "Distributions of the six lowest-p features (q = FDR-corrected p)")
d.section("Comparison with the Base Paper")
d.table(["", "Base paper [6]", "This project"], [
    ["Participants", "56 adults", f"{N_ASD + N_TD} children + 56 adults"],
    ["Split unit", "2-s epoch (inferred)", "Participant"],
    ["Templates fitted on", "All data", "Training fold"],
    ["Missing channels", "Zero-filled", "Spline-interpolated"],
    ["Baselines", "None", "Sex, cap type, band power"],
    ["Accuracy on Sheffield", "80.87%", f"{100 * SH_BEST_ACC:.1f}% (cap type alone: {100 * sh_cap['accuracy']:.1f}%)"],
], "Comparison with the base paper", widths_mm=[45, 45, 50])
d.section("Discussion")
d.para("The results do not show that microstates are unrelated to autism. MS4 power differed between groups and "
       "deserves a test in a larger sample. They show that the features used here, at this sample size, do not "
       "identify an individual, and that epoch-level evaluation and cap-layout differences are enough to produce "
       "accuracies near 70 to 80% without any real diagnostic signal.")
d.section("Limitations")
d.bullets([
    "Children were recorded with eyes open and adults with eyes closed.",
    "About 100 participants for 57 features; cross-validation error bars are near 10 points [16].",
    "SFARI groups differ in sex and IQ; Sheffield files carry no demographics.",
    "Only K = 4 microstates were tested.",
    "Only the first 180 s of each SFARI task recording were used, and the stimulus events were not modelled.",
])

# ---------------- Chapter 8
d.chapter("Conclusion and Future Work")
d.section("Conclusion")
d.para(f"The project built a complete pipeline from raw EEG to an explained prediction, with a web interface, and "
       f"used it to check a published claim. With participant-level validation, microstate features gave AUC "
       f"{f2(best['auc'])} in {N_ASD + N_TD} children and at most {100 * SH_BEST_ACC:.1f}% accuracy on the 56 adults "
       f"where 80.87% had been reported. Splitting by epoch instead of by participant, and the cap layout of the "
       f"recordings, account for most of that gap. Adding the five SFARI task paradigms did not raise accuracy, and a "
       f"{100 * TASKR['single']['XGBoost|AVSRT|ms']['accuracy']:.1f}% single-task result fell to "
       f"{100 * NESTED['accuracy']:.1f}% once the task was chosen inside the training folds.")
d.section("Future Work")
d.bullets([
    "Test MS4 spectral power in a larger, sex-balanced cohort.",
    "Record eyes-open and eyes-closed rest from the same participants.",
    "Try more microstate classes, and test the audiovisual reaction-time task alone on new children using the full recordings.",
    "Add a demographic baseline and a permutation test as a minimum standard for EEG classifiers.",
])

d.references(REFS)

# ---------------- Appendices
d.appendix("A", "User Manual")
d.para("Start the interface with:", indent=False)
d.code("conda activate asd-eeg\nstreamlit run app/streamlit_app.py --server.address 127.0.0.1")
d.para("then open http://127.0.0.1:8501 in a browser. Fig. A.1 shows the home screen.")
d.figure(UI / "ui_home.png", "Home screen of the interface", width_mm=150)
d.numbered([
    "In the left panel, choose *Dataset child* and select a participant, or choose *Upload a file* and select a "
    ".bdf, .edf, .set (with its .fdt) or .fif file with 10-20 channel names.",
    "Select *Analyse recording* (or *Clean and analyse* for uploads). Cleaning an upload takes about 30 to 60 s.",
    "On the *Analysis* tab, read the quality-control numbers, the probability scale, the microstate sequence and the chart of feature contributions.",
    "Open *Model performance* for the cross-validation results and *Method* for the microstate maps.",
])
d.figure(UI / "ui_performance.png", "Model performance tab", width_mm=150)
d.appendix("B", "Running the Code")
d.code('''conda create -n asd-eeg python=3.11 -y
conda activate asd-eeg
pip install -r requirements.txt
python scripts/01_download.py      # ~5.3 GB
python scripts/02_preprocess.py --n-jobs 6
python scripts/03_qc_report.py
python scripts/04_make_splits.py
python scripts/05_features.py
python scripts/06_train.py         # model, figures
python scripts/07_leakage_demo.py
python scripts/08_sheffield.py     # Sheffield data
python docs/build_paper.py
python docs/build_report.py
/usr/bin/python3 docs/update_fields.py \
    docs/output/project_report.docx''')

path = OUT / "project_report.docx"
d.save(path)
print("wrote", path)
