"""Short hand-out: data, pipeline, training and results. docs/output/pipeline_and_training.docx (+ .pdf)."""
import subprocess
import sys
from pathlib import Path

from docx.shared import Mm, Pt

sys.path.insert(0, str(Path(__file__).parent))
from content import (BEST, DEMO, FIG, FUS, FUS_BEST, LEAK, MC, N_ASD, N_TD, NESTED, PERM, SEX, SH, SH_BEST_ACC,  # noqa: E402
                     STATS, STUDENT_EMAILS, TASKR, TITLE, TPERM, f2)
from report_docx import ReportDoc  # noqa: E402

OUT = Path(__file__).parent / "output"


class Handout(ReportDoc):
    """ReportDoc with plain numbering (1, 2, ... / Figure 1, Table 1) and no chapter pages."""

    def __init__(self):
        super().__init__()
        s = self.doc.sections[0]
        s.left_margin = s.right_margin = Mm(22)
        s.top_margin = s.bottom_margin = Mm(20)
        self.text_width = Mm(210 - 44)
        self.doc.styles["Normal"].paragraph_format.line_spacing = 1.2
        self.doc.styles["Normal"].font.size = Pt(11)

    def h(self, title):
        self.sec += 1
        self.doc.add_heading(f"{self.sec}.  {title}", level=2)

    def _caption(self, label, num, text, above=False):
        p = self.doc.add_paragraph(style=self._caption_style(f"{label} Caption"))
        p.paragraph_format.space_after = Pt(10 if not above else 4)
        if above:
            p.paragraph_format.keep_with_next = True
        self.run(p, f"{label} {num}: ", bold=True, size=10)
        self.rich(p, text, size=10)


pct = lambda x: f"{100 * x:.1f}%"
best, lw, ls = MC[BEST], LEAK["epoch_wise"], LEAK["subject_wise"]
fb, av = FUS[FUS_BEST], TASKR["single"]["XGBoost|AVSRT|ms"]
top = STATS.iloc[0]

d = Handout()
d.centered("Data, Pipeline and Training", 18, bold=True, after=2)
d.centered(TITLE, 12, italic=True, after=4)
d.centered("[Student Name 1], [Student Name 2], [Student Name 3], [Student Name 4]  ·  Guide: [Guide Name]", 10, after=0)
d.centered("  ·  ".join(STUDENT_EMAILS), 9, after=12)

d.h("What the project does")
d.para("We take raw EEG from children, clean it, describe each child's brain activity as a sequence of four "
       "\"microstates\" (short, stable scalp patterns), turn that into 57 numbers per child, and train classifiers to "
       "tell autistic (ASD) from typically developing (TD) children. The main design rule is that a child is never in "
       "the training set and the test set at the same time, because that leak is what produces the 80%+ accuracies "
       "reported in earlier work.", indent=False)

d.h("Data")
d.table(["Item", "Details"], [
    ["Dataset", "SFARI_EEG, OpenNeuro ds006780 (public, CC0)"],
    ["Participants", "Children aged 8–13: 66 ASD, 44 TD, 28 siblings of autistic children"],
    ["Recording", "BioSemi, 64 channels, 512 Hz, 60 Hz mains (USA)"],
    ["Main paradigm", "Resting state, eyes open, up to 6 × 1 min per child"],
    ["Extra paradigms", "Five seated tasks (ASSR, AVSRT, Beep-Flash, FAST, IC), first 180 s of each"],
    ["After cleaning", f"{N_ASD} ASD + {N_TD} TD used for training; {DEMO['ASD SIBLING']['n']} siblings kept aside"],
    ["Second dataset", "Sheffield: 28 autistic + 28 control adults, eyes closed (base paper's data)"],
], "Datasets", widths_mm=[38, 120])
d.para(f"Group differences in the included children: ASD {DEMO['ASD']['m']} boys / {DEMO['ASD']['f']} girls, "
       f"TD {DEMO['TD']['m']} / {DEMO['TD']['f']}; mean IQ {DEMO['ASD']['iq']} vs {DEMO['TD']['iq']}. Because sex "
       f"differs, every result is compared with a model that only knows the child's sex.", indent=False)

d.h("Pipeline")
d.figure(FIG / "fig_pipeline.png", "Pipeline overview; coloured steps are re-fitted inside every training fold",
         width_mm=68)
d.table(["Step", "What is done", "Setting"], [
    ["1. Load", "Read BDF, keep 64 EEG channels, attach electrode positions", "BioSemi-64 montage"],
    ["2. Filter", "Remove mains noise, keep useful band", "Notch 60 Hz + harmonics, 1–100 Hz"],
    ["3. Bad channels", "Find dead/noisy channels and rebuild them from neighbours", "Robust z > 3.5, spline interpolation"],
    ["4. Re-reference", "Average reference", "—"],
    ["5. ICA", "Split signal into 20 components; ICLabel removes eye, muscle, heart, line and channel noise",
     "Extended infomax, p ≥ 0.70"],
    ["6. Final filter", "Keep 1–45 Hz, downsample", "256 Hz"],
    ["7. Epochs", "Cut into 2-s pieces, drop noisy pieces", "Reject > 150 µV; need ≥ 60 s clean"],
    ["8. Microstates", "Find GFP peaks, cluster into 4 maps, label every time point",
     "Modified K-means, K = 4, 20 restarts, 2–20 Hz"],
    ["9. Features", "57 numbers per child (Table 3)", "—"],
    ["10. Classify", "LR, SVM, Random Forest, XGBoost, LightGBM", "Nested tuning (Section 5)"],
    ["11. Explain", "SHAP values show which features drove each prediction", "On test children only"],
], "Processing steps", widths_mm=[26, 82, 58], size=9.5)
d.table(["Group", "Count", "Examples"], [
    ["Temporal", "16", "Mean duration, coverage, occurrence per second, explained variance of each state"],
    ["Transition", "14", "Probability of moving from one state to another; transition entropy"],
    ["Complexity", "7", "Switching rate, Lempel-Ziv complexity, dwell-time entropy"],
    ["State-spectral", "20", "Delta/theta/alpha/beta/gamma power while each state is active"],
], "The 57 microstate features", widths_mm=[30, 16, 120], size=9.5)

d.h("How we trained")
d.bullets([
    "5-fold cross-validation split by child, stratified by group and sex, so every fold has the same mix. "
    "No child is ever in both the training and test fold.",
    "The four microstate maps are learned again inside each fold from the training children only.",
    "Scaling and hyper-parameter tuning happen inside the training fold (inner 3-fold grid search, scored by AUC).",
    "The tuned model predicts the held-out children; this repeats for all 5 folds, so every child gets exactly one "
    "unbiased prediction.",
    "For the extra paradigms: either one model per paradigm with the probabilities averaged (late fusion), or all "
    "features in one model (early fusion).",
    "Fixed random seed 42, so every number can be reproduced by re-running the scripts.",
])
d.table(["Model", "Fixed settings", "Tuned (grid)"], [
    ["Logistic Regression", "Standardised inputs", "C ∈ {0.01, 0.1, 1}"],
    ["SVM (RBF)", "Standardised inputs", "C ∈ {0.1, 1, 10}, gamma ∈ {scale, 0.01}"],
    ["Random Forest", "500 trees", "max depth ∈ {3, none}, min leaf ∈ {1, 5}"],
    ["XGBoost", "300 trees, learning rate 0.05, subsample 0.8", "max depth ∈ {2, 3}, min child weight ∈ {1, 5}"],
    ["LightGBM", "300 trees, learning rate 0.05, subsample 0.8", "leaves ∈ {4, 8}, min child samples ∈ {5, 10}"],
], "Classifiers and hyper-parameters", widths_mm=[34, 62, 70], size=9.5)
d.para("Checks on every result: a 200-run permutation test (labels shuffled, whole pipeline re-run), a sex-only "
       "baseline, a band-power baseline without microstates, and the same model run with a leaky epoch-level split "
       "to measure how much leakage inflates accuracy.", indent=False)

d.h("Results")
d.table(["Experiment", "Accuracy", "AUC", "Note"], [
    [f"Resting state, {BEST} (main result)", pct(best["accuracy"]), f2(best["auc"]),
     f"permutation p = {PERM['p_value']:.2f}"],
    ["Sex only (no EEG)", pct(SEX["accuracy"]), f2(SEX["auc"]), "baseline to beat"],
    ["Same features, leaky epoch split", "—", f2(lw["child_auc"]), f"vs {f2(ls['child_auc'])} split by child"],
    ["All 6 paradigms, late fusion", pct(fb["accuracy"]), f2(fb["auc"]), f"permutation p = {TPERM['p_value']:.2f}"],
    ["AVSRT task alone, picked after testing", pct(av["accuracy"]), f2(av["auc"]), "best of 36, optimistic"],
    ["Best task chosen fairly inside folds", pct(NESTED["accuracy"]), f2(NESTED["auc"]), "honest version of the row above"],
    ["Sheffield adults (base paper's data)", pct(SH_BEST_ACC), f2(max(SH[k]["auc"] for k in ("LR", "RF", "XGBoost"))),
     "base paper reported 80.87%"],
    ["Sheffield, cap type only (no EEG)", pct(SH["cap_only"]["accuracy"]), f2(SH["cap_only"]["auc"]), "all 128-ch files are controls"],
], "Main numbers (participant-level 5-fold cross-validation)", widths_mm=[62, 20, 14, 70], size=9.5)
d.para(f"One feature differed between groups after correcting for multiple tests: theta power during microstate 4 "
       f"was higher in autistic children (Cohen's d = {top['cohens_d']:.2f}, q = {top['p_fdr']:.3f}).", indent=False)

d.h("What we can claim")
d.bullets([
    f"Tested fairly, microstate features give about {pct(best['accuracy'])} accuracy (AUC {f2(best['auc'])}), "
    "not significantly better than chance and below a sex-only model.",
    "Higher numbers come from leakage (epoch-level splits), confounds (sex, EEG cap type) and choosing the best "
    "setup after seeing the test results. We measured each of these effects directly.",
    "Adding five task paradigms did not improve accuracy.",
    "MS4 theta power is a candidate marker worth testing in a larger, sex-balanced group.",
])

d.h("Code")
d.table(["Script", "Purpose"], [
    ["01_download.py – 04_make_splits.py", "Download, clean, quality report, participant-level folds"],
    ["05_features.py, 06_train.py", "Per-fold microstate templates and features; training, baselines, SHAP, permutation test"],
    ["07_leakage_demo.py, 08_sheffield.py", "Leaky vs fair split; replication on Sheffield adults"],
    ["10_ – 14_*.py", "Task paradigms: download, clean, features, fusion, fair in-fold selection"],
    ["app/streamlit_app.py", "Web interface: analyse a dataset child or an uploaded EEG file"],
], "Where each step lives in the code", widths_mm=[66, 100], size=9.5)

path = OUT / "pipeline_and_training.docx"
d.save(path)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(path)], check=True,
               capture_output=True)
print("wrote", path, "and", path.with_suffix(".pdf"))
