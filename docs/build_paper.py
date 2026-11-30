"""Builds the IEEE conference paper: docs/output/paper_ieee.docx (+ .pdf via LibreOffice)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from content import (ABL, BEST, DEMO, FIG, LEAK, MC, N_ASD, N_EXCL, N_RS, N_TD, PERM, PLACEHOLDER_AUTHORS, QC,  # noqa: E402
                     R, REFS, ROOT, SEX, SH, SH_BEST_ACC, SH_EP, SH_MODEL_ACC, SHEF, STATS, TITLE, f2, sci,
                     AVSRT_P, EARLY_BEST, FUS, FUS_BEST, N_SINGLE, NESTED, TASKR, TPERM)
from ieee_docx import (IEEEDoc, bar, frac, m, nary, paren, sqrt, sub, subsup, sup, t, under)  # noqa: E402

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ numbers used in the text
inc = QC[QC["included"]]
at = inc[inc.group.isin(["ASD", "TD"])]
sex_p = stats.chi2_contingency(pd.crosstab(at.group, at.sex))[1]
iq_p = stats.mannwhitneyu(at.loc[at.group == "ASD", "fsiq"].dropna(), at.loc[at.group == "TD", "fsiq"].dropna()).pvalue
feat_all = pd.read_csv(ROOT / "data/derivatives/features/features_all.csv")
dur = feat_all[[f"MS{k}_duration_ms" for k in range(1, 5)]].mean()
switch = feat_all["switching_rate_per_s"].mean()
best = MC[BEST]
xgb = MC["XGBoost"]
conv = MC["XGBoost [conventional]"]
top = STATS.iloc[0]
n_fdr = R["n_features_fdr05"]
n_unc = R["n_features_p05_uncorrected"]
lw, ls = LEAK["epoch_wise"], LEAK["subject_wise"]
lp = LEAK["pvalues"]
sh_best = max(["LR", "RF", "XGBoost"], key=lambda k: SH[k]["auc"])
sh_b = SH[sh_best]
sh_cap = SH["cap_only"]
she, shs = SH_EP["epoch_wise"], SH_EP["subject_wise"]
srs = R["srs2_vs_oof_probability"]
abl_keys = list(ABL)


def verdict(auc):
    return "close to chance" if auc < 0.65 else ("modest" if auc < 0.75 else "clear")


# ------------------------------------------------------------------ document
d = IEEEDoc()
d.title(TITLE)
d.authors(PLACEHOLDER_AUTHORS)
d.start_two_columns()

d.abstract(
    "Published machine-learning studies report that resting-state EEG microstate features identify autism spectrum "
    "disorder (ASD) with about 80% accuracy. When short EEG epochs, not participants, are split into training and "
    "test folds, one person can appear on both sides. We tested whether microstate features still separate the groups "
    "when that leak is closed. The pipeline removes artifacts with independent component analysis and ICLabel, learns four "
    "microstate templates by modified K-means inside each training fold, and computes 57 temporal, transition, complexity "
    f"and state-specific spectral features per participant. Five classifiers were evaluated with participant-level "
    f"cross-validation on {N_ASD} autistic and {N_TD} typically developing children aged 8 to 13 years, and on the 56-adult "
    f"Sheffield dataset used by a study that reported 80.87% accuracy. In children, the best model reached an area under "
    f"the ROC curve (AUC) of {f2(best['auc'])} (permutation p = {PERM['p_value']:.2f}), below a baseline that used only the "
    f"child's sex (AUC {f2(SEX['auc'])}). Splitting by epoch instead of by participant raised the child-level AUC from "
    f"{f2(ls['child_auc'])} to {f2(lw['child_auc'])} on identical features. In the adults, participant-level accuracy "
    f"was {100 * min(SH_MODEL_ACC):.1f}% to {100 * SH_BEST_ACC:.1f}%, no better than a model that only knew which EEG "
    f"cap was used ({100 * sh_cap['accuracy']:.1f}%), and epoch-wise splitting raised it to {100 * she['child_accuracy']:.1f}%. "
    f"Theta power during one microstate was the only feature that differed between groups after false discovery rate "
    f"correction. Microstate features alone did not give a usable ASD classifier in either cohort.")
d.keywords(["Autism spectrum disorder", "EEG microstates", "data leakage", "cross-validation",
            "explainable machine learning", "resting-state EEG"])

# ================================================================== I. INTRODUCTION
d.h1("Introduction")
d.para("Autism spectrum disorder (ASD) is diagnosed from behaviour. A trained clinician observes the child, interviews the "
       "parents and scores instruments such as the ADOS-2, which takes hours and depends on specialist time that many "
       "regions do not have [1]. A physiological measure that could support this assessment would help, and EEG is a "
       "practical candidate: it is cheap, portable and records brain activity at millisecond resolution [11], [12].")
d.para("EEG microstates are one way to summarise that activity. The scalp potential field stays in one of a few quasi-stable "
       "configurations for roughly 60 to 120 ms and then switches to another [2], [3]. Four template maps usually explain "
       "a large share of the variance, and the time spent in each map changes with age [5]. Studies in adults [7], children [8] and "
       "young children [9] with ASD have reported altered microstate dynamics, and Das et al. [10] reviewed this work.")
d.para("Machine-learning papers have gone further and claimed diagnostic accuracy. Kuriyakose and M. [6] extracted about "
       "80 microstate features from 56 adults and reported 80.87% accuracy with XGBoost, with Mann-Whitney p-values as "
       "small as 10^-277^. With 28 people per group, a rank test cannot produce a p-value that small unless every "
       "2-s epoch is counted as an independent observation. If the cross-validation folds were built the same way, epochs "
       "from one person sat in both the training and the test set. Kapoor and Narayanan [15] list this kind of leakage "
       "among the most common causes of irreproducible results in machine-learning-based science, and Varoquaux [16] "
       "showed that cross-validation on samples of this size has error bars of about 10 percentage points even without "
       "leakage. A pooled analysis of 776 participants found only sparse resting-state EEG differences between autistic "
       "and non-autistic people [14].")
d.para("No study we found has re-run a microstate classifier with participant-level validation, both on an independent "
       "cohort and on the original data. This paper does both. Its contributions are:")
d.numbered([
    f"A microstate pipeline in which templates, scaling, hyper-parameters and feature selection are all fitted inside "
    f"the training fold, evaluated on {N_ASD + N_TD} children from the SFARI_EEG dataset [17].",
    "A side-by-side test of epoch-wise and participant-wise splitting on the same features in two cohorts, which measures "
    "how much the split alone changes accuracy and p-values.",
    "A replication on the Sheffield adult recordings used in [6], including a cap-layout confound that was not reported "
    "before.",
    "Baselines (sex only and conventional band power) and a 200-run permutation test that set the bar a microstate "
    "model has to clear.",
])
d.para("Section II reviews related work. Section III describes the data and methods, Section IV the experimental setup, "
       "and Section V the results. Section VI concludes.")

# ================================================================== II. RELATED WORK
d.h1("Related Work")
d.h2("EEG microstates in ASD")
d.para("Microstate analysis was introduced by Lehmann et al. [3], who segmented alpha-band map series into periods of "
       "stable topography. Pascual-Marqui et al. [4] formalised the polarity-invariant modified K-means algorithm used by "
       "most later work, and Michel and Koenig [2] reviewed its use for whole-brain network dynamics. In ASD, "
       "D'Croz-Baron et al. [7] analysed resting microstates in young adults, Takarae et al. [8] reported atypical "
       "resting-state network activity in children and adolescents, and Bochet et al. [9] found altered temporal "
       "dynamics in young autistic children. Das et al. [10] reviewed these studies.")
d.h2("EEG-based ASD classification")
d.para("Bosl et al. [11] used EEG complexity measures to separate infants at high and low familial risk of ASD. Wang et "
       "al. [12] reviewed resting-state EEG abnormalities reported in ASD, and Milne et al. [13] compared categorical and "
       "dimensional analyses of resting EEG in autistic adults. Kuriyakose and M. [6] combined temporal, spectral, "
       "complexity and transition features of microstates and explained XGBoost predictions with SHAP [24]. Their "
       "dataset was the Sheffield recording set [23] that we reuse here. Dede et al. [14] pooled five resting-state "
       "studies with 776 participants and found few group differences that held up.")
d.h2("Leakage and small-sample validation")
d.para("Leakage happens when information from the test set reaches the model during training. For EEG, the usual route "
       "is splitting epochs instead of people: neighbouring epochs from one recording share the person's skull "
       "thickness, electrode impedances and resting rhythm, so a model can recognise the person instead of the "
       "diagnosis [15]. Fitting microstate templates, scalers or SHAP-based feature selection on all data before cross-"
       "validation leaks information in the same way. Small test folds add variance on top [16]. The gap this paper "
       "addresses is the missing participant-level check of microstate classifiers.")

# ================================================================== III. METHODOLOGY
d.h1("Proposed Methodology")
d.para("Fig. 1 shows the pipeline. Every step from microstate template fitting onward runs separately inside each "
       "cross-validation fold, so test participants never influence the model.")
d.figure(FIG / "fig_pipeline.png", "Overview of the leakage-free microstate pipeline. Orange and green steps are refitted "
         "inside every training fold.", full_width=False)

d.h2("Datasets")
d.para(f"*SFARI_EEG* [17] (OpenNeuro ds006780 v1.0.0, CC0) contains 64-channel BioSemi recordings at 512 Hz from children "
       f"aged 8 to 13 years. Resting state was recorded with eyes open in up to six 1-min blocks over two sessions. "
       f"{N_RS} children had resting data: 63 autistic, 40 typically developing (TD) and 26 siblings of autistic "
       f"children. The study was approved by the Institutional Review Board of the Albert Einstein College of Medicine "
       f"(IRB 2021-13433). Siblings were kept out of training and used only as a separate held-out group, because the "
       f"dataset gives no family identifiers.")
d.para("*Sheffield* [23] contains a 150-s eyes-closed resting period from 28 autistic and 28 non-autistic adults aged 18 "
       "to 68 years, recorded with BioSemi at 512 Hz and shared as EEGLAB files under CC BY 4.0. Channel counts vary from "
       "47 to 63 per file and Cz is absent from every file. Nine files, all from the control group, use BioSemi-128 "
       "electrode labels instead of 10-20 names, which means the cap layout itself carries group information.")

d.h2("Preprocessing")
d.para("Each recording was notch-filtered at the mains frequency and its harmonics (60 Hz for SFARI, 50 Hz for Sheffield) "
       "and band-pass filtered at 1 to 100 Hz with MNE-Python [18]. Bad channels were flagged when the robust z-score of "
       "their log-variance exceeded 3.5 in magnitude, or when the median of their five highest correlations with other "
       "channels fell more than 3.5 robust standard deviations below the median. These statistics were computed on a "
       "median-referenced copy. BioSemi data are stored without a reference, and channels next to the CMS electrode "
       "look flat before re-referencing; our first version flagged P1 and Pz in two of three test children for this "
       "reason. Flagged channels were interpolated with spherical splines and the data were re-referenced to the "
       "average.")
d.para("Extended-infomax ICA with 20 components was fitted, and ICLabel [19] removed components labelled eye blink, "
       "muscle, heart, line noise or channel noise with probability at least 0.70. The cleaned signal was filtered at "
       "1 to 45 Hz, resampled to 256 Hz and cut into non-overlapping 2-s epochs. Epochs with a peak-to-peak amplitude "
       "above 150 µV were dropped, and participants with less than 60 s of clean data were excluded. Sheffield "
       "recordings were then projected onto one common 64-electrode grid by spherical-spline interpolation, instead "
       "of filling missing channels with zeros as in [6].")

d.h2("Microstate segmentation")
d.para("Microstates were computed on a 2 to 20 Hz copy of the data, the band recommended in [2]. The global field power "
       "(GFP) at time *t* over *N* electrodes is")
e_gfp = d.equation(m(t("GFP"), paren("t"), "=", sqrt(m(frac("1", "N"), nary("∑", "i=1", "N",
                   sup(paren(m(sub("V", "i"), paren("t"), "−", bar("V"), paren("t"))), "2"))))))
d.para(f"where *V*~i~ is the potential at electrode *i* and the bar denotes the average across electrodes. Up to 1,500 "
       f"topographies at GFP peaks were taken per participant and scaled to unit norm. Modified K-means [4] with *K* = 4 "
       f"and 20 random restarts then found four template maps *a*~k~ that maximise the global explained variance")
e_gev = d.equation(m(t("GEV"), "=", frac(nary("∑", "t", "", sup(paren(m(t("GFP"), paren("t"), "·",
                   paren(t("corr"), "|", "|"))), "2")), nary("∑", "t", "", m(t("GFP"), sup(paren("t"), "2"))))))
d.para("where corr is the correlation between the map at *t* and its assigned template, ignoring polarity. Every sample "
       "*v*~t~ of the 2 to 20 Hz signal was then labelled with the best-matching template,")
e_bf = d.equation(m(sub("L", "t"), "=", under("arg max", "k"), frac(paren(m(sup(sub("a", "k"), "⊤"), sub("v", "t")),
                  "|", "|"), paren(sub("v", "t"), "‖", "‖"))))
d.para("and segments shorter than 30 ms were merged into the preceding segment. The templates were fitted only on the "
       "training participants of each fold. After fitting, each fold's maps were matched to a reference set by the "
       "Hungarian algorithm, so that MS1 to MS4 mean the same maps in every fold. This step only renames states and "
       "does not change any feature value.")

d.h2("Feature extraction")
d.para("For each participant, *T* labelled samples were pooled over all clean epochs. Coverage *C*~k~, mean duration "
       "*D*~k~ and occurrence *O*~k~ of state *k* are")
d.equation(m(sub("C", "k"), "=", frac("1", "T"), nary("∑", "t=1", "T", m("δ", paren(m(sub("L", "t"), "=", "k")))),
             ",   ", sub("D", "k"), "=", frac("1", sub("n", "k")), nary("∑", "j=1", sub("n", "k"), sub("d", "j")),
             ",   ", sub("O", "k"), "=", frac(sub("n", "k"), sub("T", "s"))))
d.para("where *n*~k~ is the number of complete segments of state *k*, *d*~j~ their durations in ms and *T*~s~ the clean "
       "recording length in seconds. Segments cut by an epoch edge were left out of the duration estimate. Transition "
       "probabilities were counted on the run-collapsed label sequence,")
d.equation(m(sub("P", "ij"), "=", frac(sub("N", "ij"), nary("∑", "j′≠i", "", sub("N", m("i", "j′"))))))
d.para("where *N*~ij~ counts direct switches from state *i* to state *j*. Transition entropy, 3-gram entropy and the "
       "dwell-time entropy of each state use the Shannon form")
d.equation(m("H", "=", "−", nary("∑", "x", "", m(sub("p", "x"), sub(t("log"), "2"), sub("p", "x")))))
d.para("over the corresponding empirical distribution. Lempel-Ziv complexity [20] of the label sequence, switching rate "
       "and the GEV of each state completed the temporal set. State-specific spectral power uses the band-limited "
       "Hilbert envelope *P*~b~(*t*), averaged over electrodes, for the delta (1 to 4 Hz), theta (4 to 8 Hz), alpha "
       "(8 to 13 Hz), beta (13 to 30 Hz) and gamma (30 to 45 Hz) bands:")
d.equation(m(subsup("R", "k", "b"), "=", t("log"), paren(frac(m(sub(t("mean"), m(sub("L", "t"), "=", "k")), sub("P", "b"),
             paren("t")), m(sub(t("mean"), "t"), sub("P", "b"), paren("t"))))))
d.para("A positive value means band *b* is stronger while state *k* is active than on average. Table I lists the four "
       "feature groups. A conventional baseline without microstates used relative band power in five scalp regions "
       "(25 features).")
d.table(["Group", "n", "Features"], [
    ["Temporal", "16", "duration, coverage, occurrence, GEV per state"],
    ["Transition", "14", "12 transition probabilities, transition and 3-gram entropy"],
    ["Complexity", "7", "switching rate, Lempel-Ziv, total GEV, dwell entropy per state"],
    ["State spectral", "20", "5 bands × 4 states, eq. (7)"],
], "Microstate feature groups (57 features per participant)", widths_mm=[20, 7, 59])

d.h2("Classification and statistics")
d.para("Logistic regression (LR), RBF support vector machine (SVM), random forest (RF), XGBoost [21] and LightGBM were "
       "trained on the 57 features. Hyper-parameters were tuned by grid search with inner 3-fold cross-validation on "
       "the training participants only, optimising AUC. The outer loop was 5-fold cross-validation stratified by group "
       "and sex, with every participant in exactly one test fold. Three baselines were run through the same loop: sex "
       "only, conventional band power, and microstate plus band-power features. To repeat the SHAP selection of [6] "
       "without leakage, SHAP [24] values were computed on each training fold, the 20 most important features were kept "
       "and the model was refitted before predicting the test fold. A 200-run permutation test shuffled the labels and "
       "repeated the full cross-validation to estimate the AUC expected by chance.")
d.para("Group differences in each feature were tested with the Mann-Whitney U test on one value per participant, with "
       "Cohen's *d* and Cliff's delta as effect sizes,")
d.equation(m("δ", "=", frac(m(t("count"), paren(m("x", ">", "y")), "−", t("count"), paren(m("x", "<", "y"))),
             m(sub("n", "1"), sub("n", "2")))))
d.para("where *x* and *y* run over ASD and TD values and count() is the number of such pairs. P-values were corrected for 57 tests with the Benjamini-Hochberg false discovery rate (FDR) [22].")

d.h2("Leakage experiment")
d.para("To reproduce the protocol of [6], 44 microstate features (temporal, transition and state spectral) were computed "
       "for every 2-s epoch. The same XGBoost model was evaluated twice with 10 folds: once with epochs shuffled into "
       "folds regardless of who they came from, and once with all epochs of a participant kept in the same fold. "
       "Participant-level scores average the epoch probabilities of each person. Mann-Whitney tests were also run "
       "both on epochs and on participant means. The steps are:")
d.numbered([
    "Clean each recording and cut it into 2-s epochs.",
    "Fit four microstate templates on training participants only.",
    "Backfit labels and compute features per participant (or per epoch for the leakage test).",
    "Tune and train each classifier on the training fold; predict the held-out participants.",
    "Repeat for all folds; score pooled out-of-fold predictions and run the permutation test.",
])

# ================================================================== IV. EXPERIMENTAL SETUP
d.h1("Experimental Setup")
d.para("All experiments ran on a laptop with a 12th-generation Intel Core i7-12650H (16 threads) and 38 GB of RAM; no GPU "
       "was needed. Software: Python 3.11.18, MNE-Python 1.13.2, mne-icalabel 0.10.0, scikit-learn 1.9.1, XGBoost "
       "3.2.0, LightGBM 4.7.0 and SHAP 0.51.0. The random seed was 42 everywhere. Cleaning took about 40 s per SFARI "
       "participant on one core, and the full SFARI evaluation, including the permutation test, finished in under an hour.")
d.para("Search grids were: LR, *C* ∈ {0.01, 0.1, 1}; SVM, *C* ∈ {0.1, 1, 10} and γ ∈ {scale, 0.01}; "
       "RF (500 trees), maximum depth ∈ {3, none} and minimum leaf size ∈ {1, 5}; XGBoost (300 trees, learning "
       "rate 0.05), maximum depth ∈ {2, 3} and minimum child weight ∈ {1, 5}; LightGBM (300 trees), leaves "
       "∈ {4, 8} and minimum child samples ∈ {5, 10}. ASD is the positive class. We report accuracy, balanced "
       "accuracy (the mean of sensitivity and specificity, which corrects for the 57:40 class ratio), sensitivity, "
       "specificity, F1 score and AUC, all computed on pooled out-of-fold predictions.")

# ================================================================== V. RESULTS
d.h1("Results and Discussion")
d.h2("Data quality")
d.para(f"Of {N_RS} SFARI children with resting data, {N_EXCL} were excluded for having less than 60 s of clean EEG "
       f"(6 autistic, 1 sibling). Table II describes the rest. The autistic group had more boys than the TD group "
       f"(χ² test p = {sex_p:.3f}) and a lower full-scale IQ (Mann-Whitney p = {iq_p:.3f}). Age, clean "
       f"recording length, number of interpolated channels and number of removed ICA components did not differ "
       f"(all p > 0.10). The sex difference matters because a model can learn sex from EEG and appear to detect autism.")
d.table(["", "ASD", "TD", "Sibling"], [
    ["n (male/female)"] + [f"{DEMO[g]['n']} ({DEMO[g]['m']}/{DEMO[g]['f']})" for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Age, years"] + [DEMO[g]["age"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Full-scale IQ"] + [DEMO[g]["iq"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Clean EEG, s"] + [DEMO[g]["clean"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["Bad channels"] + [DEMO[g]["bad"] for g in ["ASD", "TD", "ASD SIBLING"]],
    ["ICA comps removed"] + [DEMO[g]["ica"] for g in ["ASD", "TD", "ASD SIBLING"]],
], "SFARI participants after quality control (mean ± SD)", widths_mm=[27, 20, 20, 19])

d.h2("Microstate templates")
d.para(f"The four templates fitted on all {N_ASD + N_TD} children explained {100 * 0.516:.1f}% of the variance at GFP "
       f"peaks. Templates fitted inside each training fold correlated with them at |r| ≥ 0.987, so the maps are "
       f"stable across folds. Fig. 2 shows them: MS1 has an anterior-posterior axis, MS2 a right-frontal to "
       f"left-posterior diagonal, MS3 a central maximum and MS4 a left-right axis. Mean durations were "
       f"{dur.min():.0f} to {dur.max():.0f} ms and the label switched {switch:.1f} times per second, which falls in the "
       f"60 to 120 ms range reported in [2]. An earlier run on the 1 to 45 Hz signal without smoothing gave 33 ms "
       f"segments, which is why the 2 to 20 Hz band and the 30 ms rule were adopted.")
d.figure(FIG / "fig_microstate_maps.png", f"Microstate templates from {N_ASD + N_TD} SFARI children (2 to 20 Hz, GFP "
         f"peaks, modified K-means, K = 4). Polarity is arbitrary.")

d.h2("Classification")
rows = []
for k, lab in [("LR", "LR"), ("SVM", "SVM"), ("RF", "RF"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"),
               ("LR [sex_only]", "Sex only (LR)"), ("XGBoost [conventional]", "Band power (XGB)"),
               ("XGBoost [microstate+conventional]", "MS + band power (XGB)")]:
    v = MC[k]
    rows.append([lab] + [f"{v[c]:.2f}" for c in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auc"]])
d.table(["Model", "Acc", "bAcc", "Sens", "Spec", "F1", "AUC"], rows,
        f"Participant-level 5-fold CV on SFARI ({N_ASD} ASD, {N_TD} TD)", widths_mm=[28, 10, 10, 10, 10, 9, 9])
d.para(f"Table III and Fig. 3 give the results. The best microstate model was {BEST}, with AUC {f2(best['auc'])} and "
       f"balanced accuracy {f2(best['balanced_accuracy'])}. XGBoost, the model favoured in [6], reached AUC "
       f"{f2(xgb['auc'])}. The fold-to-fold standard deviation of AUC was {MC['RF']['fold_auc_sd']:.2f} for RF, so "
       f"the differences between the tree models are within noise. In the permutation test, {PERM['model']} with "
       f"default settings scored AUC {f2(PERM['auc_untuned'])}; shuffled labels gave a mean of "
       f"{f2(PERM['null_mean'])} and a 95th percentile of {f2(PERM['null_95pct'])}, so p = {PERM['p_value']:.2f}. The "
       f"result is {verdict(best['auc'])} and not statistically different from guessing.")
d.para(f"The sex-only baseline reached AUC {f2(SEX['auc'])}, higher than every EEG model, because the TD group is half "
       f"girls and the ASD group is 23% girls. Its balanced accuracy is 0.50 because at the 0.5 threshold it calls every "
       f"child autistic. Conventional band power did no better than microstates (AUC {f2(conv['auc'])}), and combining "
       f"the two did not help (AUC {f2(MC['XGBoost [microstate+conventional]']['auc'])}). Low specificity for most "
       f"models (0.08 to 0.45) shows the same pull toward the majority class.")
d.figure(FIG / "fig_roc.png", "Out-of-fold ROC curves on SFARI. Dashed lines are baselines; the grey diagonal is chance. "
         "AUC in brackets.")

d.h2("Ablation and SHAP selection")
ab_lab = {"temporal": "T", "temporal+transition": "T + Tr", "temporal+transition+complexity": "T + Tr + Cx",
          "temporal+transition+complexity+state_spectral": "All four"}
d.table(["Feature set", "n", "Acc", "bAcc", "AUC"],
        [[ab_lab[k], str(ABL[k]["n_features"]), f2(ABL[k]["accuracy"]), f2(ABL[k]["balanced_accuracy"]), f2(ABL[k]["auc"])]
         for k in abl_keys] +
        [["SHAP top-20 (in fold)", "20", f2(R["shap_top20_infold"]["accuracy"]), f2(R["shap_top20_infold"]["balanced_accuracy"]),
          f2(R["shap_top20_infold"]["auc"])]],
        "Cumulative feature-group ablation with XGBoost", widths_mm=[34, 8, 14, 14, 14])
d.para(f"Adding feature groups in the order used by [6] did not raise performance step by step (Table IV). Temporal "
       f"features alone gave the highest AUC ({f2(ABL['temporal']['auc'])}), and the full set gave "
       f"{f2(ABL[abl_keys[-1]]['auc'])}. In [6], accuracy rose from 71.88% to 80.87% across the same four steps. When "
       f"the top 20 SHAP features were chosen inside each training fold and the model refitted, AUC was "
       f"{f2(R['shap_top20_infold']['auc'])}. Choosing features with SHAP on the full dataset before cross-validation, "
       f"which [6] appears to have done, uses the test participants' labels and would inflate this number.")

d.h2("Effect of the split: epoch-wise versus participant-wise")
d.table(["Dataset / split", "Epoch Acc", "Epoch AUC", "Person AUC"], [
    ["SFARI, epoch-wise", f2(lw["epoch_accuracy"]), f2(lw["epoch_auc"]), f2(lw["child_auc"])],
    ["SFARI, participant-wise", f2(ls["epoch_accuracy"]), f2(ls["epoch_auc"]), f2(ls["child_auc"])],
    ["Sheffield, epoch-wise", f2(she["epoch_accuracy"]), f2(she["epoch_auc"]), f2(she["child_auc"])],
    ["Sheffield, participant-wise", f2(shs["epoch_accuracy"]), f2(shs["epoch_auc"]), f2(shs["child_auc"])],
], "Same features and model, two ways of splitting (10-fold)", widths_mm=[33, 17, 17, 18])
d.para(f"Table V isolates the split. On SFARI ({LEAK['n_epochs']:,} epochs from {LEAK['n_children']} children), "
       f"participant-level AUC was {f2(lw['child_auc'])} with epoch-wise folds and {f2(ls['child_auc'])} with "
       f"participant-wise folds. On Sheffield ({SH_EP['n_epochs']:,} epochs), epoch-level accuracy was "
       f"{100 * she['epoch_accuracy']:.1f}% with epoch-wise folds and {100 * shs['epoch_accuracy']:.1f}% with "
       f"participant-wise folds; averaged per person, accuracy fell from {100 * she['child_accuracy']:.1f}% to "
       f"{100 * shs['child_accuracy']:.1f}% and AUC from {f2(she['child_auc'])} to {f2(shs['child_auc'])}. Nothing "
       f"about the data or the model changed between these rows. Fig. 4 shows the SFARI case.")
d.para(f"The p-values show the same problem. Treating SFARI epochs as independent samples gave a smallest Mann-Whitney "
       f"p of {sci(lp['min_p_epoch_level'])} and {lp['n_p_below_0.05_epoch_level']} of {lp['n_features']} features "
       f"below 0.05. With one value per child, the smallest p was {lp['min_p_child_level']:.3f} and "
       f"{lp['n_p_below_0.05_child_level']} features were below 0.05, about the 2.2 expected by chance. Epoch counts "
       f"multiply the apparent sample size by about 150, which is how p-values near 10^-277^ can arise from 56 people.")
d.figure(FIG / "fig_leakage.png", "SFARI: identical per-epoch features and XGBoost, evaluated with epoch-wise and "
         "participant-wise 10-fold splits (epoch-level scores).")

d.h2("Replication on the Sheffield adult data")
sh_rows = [[k if k != "cap_only" else "Cap type only (LR)"] + [f2(SH[k][c]) for c in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "auc"]]
           for k in ["LR", "RF", "XGBoost", "cap_only"]]
d.table(["Model", "Acc", "bAcc", "Sens", "Spec", "AUC"], sh_rows,
        "Participant-level 5-fold CV on Sheffield (28 ASD, 28 controls)", widths_mm=[30, 11, 11, 11, 11, 11])
d.para(f"All 56 Sheffield recordings passed quality control (median {SHEF['clean_seconds_median']:.0f} s of clean "
       f"data). With participant-level folds and templates fitted per fold (Table VI), the per-participant features gave "
       f"accuracy between {100 * min(SH_MODEL_ACC):.1f}% and {100 * max(SH_MODEL_ACC):.1f}% (best AUC "
       f"{f2(sh_b['auc'])}, {sh_best}). The per-epoch model of Table V, evaluated participant-wise, did better at "
       f"{100 * shs['child_accuracy']:.1f}% (AUC {f2(shs['child_auc'])}). Both are well below the 80.87% reported in "
       f"[6] on the same recordings. A model that only knew which cap layout a file "
       f"used reached accuracy {100 * sh_cap['accuracy']:.1f}% (AUC {f2(sh_cap['auc'])}). Every 128-label file is a "
       f"control, so any feature that still differs after interpolation, such as spatial smoothness, can encode the "
       f"label. Zero-filling missing channels, as in [6], leaves a visible flat-channel pattern that makes this easier. "
       f"Fig. 5 puts these accuracies next to the 80.87% reported in [6].")
d.figure(FIG / "fig_sheffield.png", "Sheffield adults, participant-level accuracy. Only the first bar lets epochs from "
         "one person appear in both training and test folds. The cap-type model uses no EEG at all.")

d.h2("Adding the SFARI task paradigms")
fb, eb, av = FUS[FUS_BEST], FUS[EARLY_BEST], TASKR["single"]["XGBoost|AVSRT|ms"]
n_task = [TASKR["n_with_task"][t] for t in TASKR["tasks"] if t != "Rest"]
n_avsrt = sum(c.startswith("AVSRT") for c in NESTED["chosen_per_fold"])
d.para(f"SFARI also holds five seated task recordings per child: auditory steady-state clicks, audiovisual reaction "
       f"time (AVSRT), intersensory attention, face processing and illusory contours. OpenNeuro served about 0.3 MB/s "
       f"per connection, so we used the first 180 s of run 1 of each task. These were cleaned with the same protocol, "
       f"treated as continuous task-state EEG, and given their own microstate templates inside each fold. Between "
       f"{min(n_task)} and {max(n_task)} of the {N_ASD + N_TD} children had clean data for each task. Averaging the "
       f"probabilities of one XGBoost model per paradigm gave {100 * fb['accuracy']:.1f}% accuracy (AUC "
       f"{f2(fb['auc'])}, permutation p = {TPERM['p_value']:.2f}). Concatenating all paradigms' features did worse, "
       f"at most {100 * eb['accuracy']:.1f}% (AUC {f2(eb['auc'])}). AVSRT alone with XGBoost reached "
       f"{100 * av['accuracy']:.1f}% (AUC {f2(av['auc'])}, its own permutation p = {AVSRT_P['p_value']:.3f}), but it was "
       f"the best of {N_SINGLE} configurations, picked after the test folds had been scored. When the paradigm, model "
       f"and feature set were instead chosen by inner cross-validation inside each training fold, AVSRT won in "
       f"{n_avsrt} of 5 folds and accuracy fell to {100 * NESTED['accuracy']:.1f}% (AUC {f2(NESTED['auc'])}). Choosing "
       f"the best configuration after seeing the results is therefore a second route to an inflated accuracy, next to "
       f"epoch-wise splitting.")

d.h2("Which features differ?")
d.para(f"Of 57 features, {n_unc} had p < 0.05 before correction and {n_fdr} after FDR correction. That one was "
       f"{top['feature'].replace('_relpow', ' relative power').replace('_', ' ')}: theta power was higher during MS4 in "
       f"autistic children (Cohen's *d* = {top['cohens_d']:.2f}, Cliff's delta = {top['cliffs_delta']:.2f}, "
       f"q = {top['p_fdr']:.3f}). It was also the top SHAP feature on test children (Fig. 6). Fig. 7 shows the six "
       f"lowest-p features; the distributions overlap heavily, which explains why no classifier separates the groups. "
       f"MS4 alpha, beta, delta and gamma power all pointed the same way without surviving correction, so the effect "
       f"may be broadband power during MS4 rather than theta alone.")
d.figure(FIG / "fig_shap_bar.png", "Mean absolute SHAP values of XGBoost, computed only on test-fold children and "
         "pooled across folds.")
d.figure(FIG / "fig_top_features.png", "The six features with the lowest Mann-Whitney p-values (one value per child). "
         "q is the FDR-corrected p-value.")
d.para(f"Two secondary checks agree. The final model gave held-out siblings a mean ASD probability of "
       f"{R['siblings']['mean_p_asd']:.2f}, but the out-of-fold means for autistic and TD children were "
       f"{R['siblings']['oof_mean_p_asd_ASD']:.2f} and {R['siblings']['oof_mean_p_asd_TD']:.2f}, too close to read "
       f"anything into the sibling value. Out-of-fold probabilities did not track SRS-2 scores "
       f"(Spearman ρ = {srs['spearman_rho']:.2f}, p = {srs['p']:.2f}, n = {srs['n']}).")

d.h2("Comparison with the existing approach")
d.table(["", "Ref. [6]", "This work"], [
    ["Data", "56 adults", f"{N_ASD + N_TD} children + 56 adults"],
    ["Split unit", "2-s epoch (inferred)", "participant"],
    ["Templates fitted on", "all data", "training fold"],
    ["SHAP selection on", "all data (inferred)", "training fold"],
    ["Missing channels", "zero-filled", "spline-interpolated"],
    ["Sex / cap baseline", "none", "reported"],
    ["Best accuracy, adults", "80.87%", f"{100 * SH_BEST_ACC:.1f}%"],
    ["Cap-type-only accuracy", "not tested", f"{100 * sh_cap['accuracy']:.1f}%"],
    ["Smallest p-value", "~10^-277^", f"{STATS['p'].min():.4f} (children)"],
], "Protocol and results compared with [6]", widths_mm=[30, 24, 32])
d.para("Table VII lists the differences. The 80.87% in [6] and our participant-level figures come from the same "
       "Sheffield recordings, and the leakage experiment reproduces most of the gap by changing only the split. We do "
       "not claim that microstates carry no information about ASD; the MS4 effect above is a candidate worth testing "
       "in a larger sample. The claim is narrower: with these feature sets and around 100 participants, microstate "
       "features do not classify individuals.")
d.h2("Limitations")
d.para("The children were recorded with eyes open and the adults with eyes closed, so the two cohorts are not directly "
       "comparable. Sample sizes are small for 57 features, and Varoquaux [16] estimates error bars near 10 points at "
       "this size. The sex and IQ imbalance in SFARI could not be removed without losing most autistic girls. Sheffield "
       "lacks demographic data in the shared files, so age and sex could not be checked there. Only K = 4 was tested, "
       "and only the first 180 s of each SFARI task recording were used.")

# ================================================================== VI. CONCLUSION
d.h1("Conclusion and Future Work")
d.para(f"We rebuilt an explainable microstate classifier for ASD with every fitting step inside the training fold and "
       f"tested it on {N_ASD + N_TD} children and on the 56 adults used by a study that reported 80.87% accuracy. In "
       f"children the best AUC was {f2(best['auc'])} (permutation p = {PERM['p_value']:.2f}), below a sex-only baseline "
       f"at {f2(SEX['auc'])}. In adults the best participant-level accuracy was {100 * SH_BEST_ACC:.1f}%, below the "
       f"{100 * sh_cap['accuracy']:.1f}% reached from the cap type alone. "
       f"Switching from participant-wise to epoch-wise splitting raised SFARI participant-level AUC from "
       f"{f2(ls['child_auc'])} to {f2(lw['child_auc'])}, and turned {lp['n_p_below_0.05_child_level']} nominally significant features into "
       f"{lp['n_p_below_0.05_epoch_level']}. Adding five task paradigms did not help ({100 * FUS[FUS_BEST]['accuracy']:.1f}% "
       f"accuracy), and a {100 * TASKR['single']['XGBoost|AVSRT|ms']['accuracy']:.1f}% single-task result fell to "
       f"{100 * NESTED['accuracy']:.1f}% once the task was chosen inside the training folds. One feature, theta power "
       f"during MS4, survived FDR correction.")
d.para("Future work should test the MS4 finding in a larger, sex-balanced sample, compare eyes-open and eyes-closed "
       "recordings from the same people, try more than four microstate classes, and report participant-level "
       "validation with a permutation test and a demographic baseline as a minimum standard for EEG classifiers of "
       "ASD.")

d.references(REFS)
docx_path = OUT / "paper_ieee.docx"
d.save(docx_path)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(docx_path)],
               check=True, capture_output=True)
print("wrote", docx_path, "and", docx_path.with_suffix(".pdf"))
