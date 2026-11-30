"""Shared facts, numbers and references for the paper and the report.

Every number used in the text comes from the result files written by the pipeline
(reports/*.json, data/derivatives/qc/qc_summary.csv). Nothing is typed in by hand.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"

R = json.loads((REP / "results.json").read_text())
LEAK = json.loads((REP / "leakage.json").read_text())
SHEF = json.loads((REP / "sheffield.json").read_text())
TASKR = json.loads((REP / "tasks_results.json").read_text())          # 13_train_tasks.py
NESTED = json.loads((REP / "nested_selection.json").read_text())      # 14_nested_selection.py
AVSRT_P = json.loads((REP / "tasks_avsrt_permutation.json").read_text())
QC = pd.read_csv(ROOT / "data" / "derivatives" / "qc" / "qc_summary.csv")
STATS = pd.read_csv(REP / "feature_statistics.csv")

STUDENT_EMAILS = ["anuthatukuluri2711@gmail.com", "sukhavasibalasri@gmail.com",
                  "nandinipalukuri15@gmail.com", "roshanaras204@gmail.com"]
PLACEHOLDER_AUTHORS = [
    *[dict(name=f"[Student Name {i}]", dept="Dept. of [Department]", org="[College Name]", city="[City], India", email=e)
      for i, e in enumerate(STUDENT_EMAILS, 1)],
    dict(name="[Guide Name]", dept="Dept. of [Department]", org="[College Name]", city="[City], India", email="[guide@college.edu]"),
]

TITLE = ("Leakage-Free Evaluation of EEG Microstate Features for Autism Classification "
         "in Two Resting-State Cohorts")


def f2(x):
    return f"{x:.2f}"


def pct(x):
    return f"{100 * x:.1f}%"


def sci(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}×10^{int(e)}^"


# ---------------------------------------------------------------- derived numbers
MC = R["model_comparison"]
EEG_MODELS = ["LR", "SVM", "RF", "XGBoost", "LightGBM"]
BEST = max(EEG_MODELS, key=lambda k: MC[k]["auc"])
SEX = MC["LR [sex_only]"]
PERM = R["permutation"]
ABL = R["ablation"]
TOP = STATS.iloc[0]
N_ASD, N_TD = R["n_children"]["ASD"], R["n_children"]["TD"]

inc = QC[QC["included"]]
DEMO = {}
for g in ["ASD", "TD", "ASD SIBLING"]:
    d = inc[inc["group"] == g]
    DEMO[g] = dict(n=len(d), m=int((d["sex"] == "m").sum()), f=int((d["sex"] == "f").sum()),
                   age=f"{d['age'].mean():.1f} ± {d['age'].std():.1f}",
                   iq=f"{d['fsiq'].mean():.1f} ± {d['fsiq'].std():.1f}",
                   clean=f"{d['clean_seconds'].mean():.0f}", bad=f"{d['n_bad_channels'].mean():.1f}",
                   ica=f"{d['n_ica_removed'].mean():.1f}")
N_EXCL = int((~QC["included"]).sum())
N_RS = len(QC)

SH = SHEF["subject_wise_cv"]
SH_EP = SHEF["epoch_protocol"]
SH_MODEL_ACC = [SH[k]["accuracy"] for k in ("LR", "RF", "XGBoost")]
SH_BEST_ACC = max(max(SH_MODEL_ACC), SH_EP["subject_wise"]["child_accuracy"])   # best honest adult accuracy

REFS = [
    'C. Lord, T. S. Brugha, T. Charman *et al.*, "Autism spectrum disorder," *Nat. Rev. Dis. Primers*, vol. 6, no. 1, Art. no. 5, 2020, doi: 10.1038/s41572-019-0138-4.',
    'C. M. Michel and T. Koenig, "EEG microstates as a tool for studying the temporal dynamics of whole-brain neuronal networks: A review," *NeuroImage*, vol. 180, pp. 577–593, 2018, doi: 10.1016/j.neuroimage.2017.11.062.',
    'D. Lehmann, H. Ozaki, and I. Pal, "EEG alpha map series: Brain micro-states by space-oriented adaptive segmentation," *Electroencephalogr. Clin. Neurophysiol.*, vol. 67, no. 3, pp. 271–288, 1987, doi: 10.1016/0013-4694(87)90025-3.',
    'R. D. Pascual-Marqui, C. M. Michel, and D. Lehmann, "Segmentation of brain electrical activity into microstates: Model estimation and validation," *IEEE Trans. Biomed. Eng.*, vol. 42, no. 7, pp. 658–665, 1995, doi: 10.1109/10.391164.',
    'T. Koenig, L. Prichep, D. Lehmann *et al.*, "Millisecond by millisecond, year by year: Normative EEG microstates and developmental stages," *NeuroImage*, vol. 16, no. 1, pp. 41–48, 2002, doi: 10.1006/nimg.2002.1070.',
    'D. Kuriyakose and G. M., "Explainable AI uncovers novel EEG microstate candidate neurophysiological markers for autism spectrum disorder," *Front. Comput. Neurosci.*, vol. 20, Art. no. 1763727, 2026, doi: 10.3389/fncom.2026.1763727.',
    'D. F. D’Croz-Baron, M. Baker, C. M. Michel, and T. Karp, "EEG microstates analysis in young adults with autism spectrum disorder during resting-state," *Front. Hum. Neurosci.*, vol. 13, Art. no. 173, 2019, doi: 10.3389/fnhum.2019.00173.',
    'Y. Takarae, A. Zanesco, B. Keehn *et al.*, "EEG microstates suggest atypical resting-state network activity in high-functioning children and adolescents with autism spectrum development," *Dev. Sci.*, vol. 25, no. 4, Art. no. e13231, 2022, doi: 10.1111/desc.13231.',
    'A. Bochet, H. F. Sperdin, T. A. Rihs *et al.*, "Early alterations of large-scale brain networks temporal dynamics in young children with autism," *Commun. Biol.*, vol. 4, no. 1, Art. no. 968, 2021, doi: 10.1038/s42003-021-02494-3.',
    'S. Das, R. Zomorrodi, P. G. Enticott *et al.*, "Resting state electroencephalography microstates in autism spectrum disorder: A mini-review," *Front. Psychiatry*, vol. 13, Art. no. 988939, 2022, doi: 10.3389/fpsyt.2022.988939.',
    'W. Bosl, A. Tierney, H. Tager-Flusberg, and C. Nelson, "EEG complexity as a biomarker for autism spectrum disorder risk," *BMC Med.*, vol. 9, no. 1, Art. no. 18, 2011, doi: 10.1186/1741-7015-9-18.',
    'J. Wang, J. Barstein, L. E. Ethridge *et al.*, "Resting state EEG abnormalities in autism spectrum disorders," *J. Neurodev. Disord.*, vol. 5, no. 1, Art. no. 24, 2013, doi: 10.1186/1866-1955-5-24.',
    'E. Milne, R. Gomez, A. Giannadou, and M. Jones, "Atypical EEG in autism spectrum disorder: Comparing a dimensional and a categorical approach," *J. Abnorm. Psychol.*, vol. 128, no. 5, pp. 442–452, 2019, doi: 10.1037/abn0000436.',
    'A. J. O. Dede, W. Xiao, N. Vaci *et al.*, "Exploring EEG resting state differences in autism: Sparse findings from a large cohort," *Mol. Autism*, vol. 16, no. 1, Art. no. 13, 2025, doi: 10.1186/s13229-025-00647-3.',
    'S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: 10.1016/j.patter.2023.100804.',
    'G. Varoquaux, "Cross-validation failure: Small sample sizes lead to large error bars," *NeuroImage*, vol. 180, pp. 68–77, 2018, doi: 10.1016/j.neuroimage.2017.06.061.',
    'S. Molholm, T. Vanneau, and J. J. Foxe, "SFARI_EEG multi-paradigm dataset (BIDS)," OpenNeuro, ds006780, v1.0.0, 2025, doi: 10.18112/openneuro.ds006780.v1.0.0.',
    'A. Gramfort, M. Luessi, E. Larson *et al.*, "MEG and EEG data analysis with MNE-Python," *Front. Neurosci.*, vol. 7, Art. no. 267, 2013, doi: 10.3389/fnins.2013.00267.',
    'L. Pion-Tonachini, K. Kreutz-Delgado, and S. Makeig, "ICLabel: An automated electroencephalographic independent component classifier, dataset, and website," *NeuroImage*, vol. 198, pp. 181–197, 2019, doi: 10.1016/j.neuroimage.2019.05.026.',
    'A. Lempel and J. Ziv, "On the complexity of finite sequences," *IEEE Trans. Inf. Theory*, vol. 22, no. 1, pp. 75–81, 1976, doi: 10.1109/TIT.1976.1055501.',
    'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.',
    'Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," *J. R. Stat. Soc. Ser. B*, vol. 57, no. 1, pp. 289–300, 1995, doi: 10.1111/j.2517-6161.1995.tb02031.x.',
    'E. Milne, "EEG data for ‘Electrophysiological signatures of brain aging in autism spectrum disorder,’" Univ. of Sheffield ORDA, dataset, 2021, doi: 10.15131/shef.data.16840351.v1.',
    'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017, pp. 4765–4774.',
]


# ---------------------------------------------------------------- paradigm experiment
TASK_NAMES = {"Rest": "Resting state", "ASSR": "Auditory steady-state", "AVSRT": "Audiovisual reaction time",
              "Beepflash": "Intersensory attention", "FAST": "Face processing", "IC": "Illusory contours"}
TASK_BEST = {t: max((k for k in TASKR["single"] if k.split("|")[1] == t), key=lambda k: TASKR["single"][k]["auc"])
             for t in TASK_NAMES}                                   # best of 3 models x 2 feature sets per task
FUS = TASKR["fusion"]
FUS_BEST = max(FUS, key=lambda k: FUS[k]["auc"])
EARLY_BEST = max((k for k in FUS if "|early|" in k), key=lambda k: FUS[k]["auc"])
TPERM = TASKR["permutation"]
N_SINGLE = len(TASKR["single"])
