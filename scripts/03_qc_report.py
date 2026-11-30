"""Collect per-child QC into one table, decide inclusion, and check group confounds.

Writes:
  data/derivatives/qc/qc_summary.csv     one row per child (QC + demographics)
  reports/qc_report.md                   tables to paste into the papers' Methods
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asd_eeg import config as C  # noqa: E402


def main():
    rows = [json.load(open(p)) for p in sorted(C.QC.glob("sub-*_qc.json"))]
    qc = pd.DataFrame(rows)
    parts = pd.read_csv(C.RAW / "participants.tsv", sep="\t", na_values=["n/a", "NAN", "NaN"])
    df = parts.merge(qc, on="participant_id", how="inner")
    df["n_bad_channels"] = df["bad_channels"].apply(lambda b: len(b) if isinstance(b, list) else None)
    df["n_ica_removed"] = df["ica_removed"].apply(lambda d: len(d) if isinstance(d, dict) else None)
    df["included"] = df["status"] == "ok"
    out = C.QC / "qc_summary.csv"
    df.drop(columns=["trace"], errors="ignore").to_csv(out, index=False)

    inc = df[df["included"]]
    L = ["# QC report — SFARI_EEG resting state\n"]
    L.append("## Inclusion by group\n")
    L.append(df.groupby("group")["status"].value_counts().unstack(fill_value=0).to_markdown() + "\n")

    L.append("## Included children: demographics and data quality\n")
    agg = inc.groupby("group").agg(
        n=("participant_id", "size"),
        male=("sex", lambda s: (s == "m").sum()),
        female=("sex", lambda s: (s == "f").sum()),
        age_mean=("age", "mean"), age_sd=("age", "std"),
        fsiq_mean=("fsiq", "mean"),
        clean_sec_mean=("clean_seconds", "mean"),
        bad_chan_mean=("n_bad_channels", "mean"),
        ica_removed_mean=("n_ica_removed", "mean"),
    ).round(2)
    L.append(agg.to_markdown() + "\n")

    L.append("## Confound checks, ASD vs TD (included only)\n")
    a, t = inc[inc.group == "ASD"], inc[inc.group == "TD"]
    tab = pd.crosstab(pd.concat([a, t])["group"], pd.concat([a, t])["sex"])
    chi = stats.chi2_contingency(tab)
    L.append(f"- **Sex**: chi2={chi[0]:.2f}, p={chi[1]:.4f}  "
             "→ if p<0.05 the classifier can learn sex; use sex-stratified splits AND report a sex-only baseline.")
    for col in ["age", "fsiq", "clean_seconds", "n_bad_channels", "n_ica_removed"]:
        u = stats.mannwhitneyu(a[col].dropna(), t[col].dropna())
        L.append(f"- **{col}**: Mann-Whitney p={u.pvalue:.4f} (ASD median {a[col].median():.2f}, "
                 f"TD median {t[col].median():.2f})")
    L.append("\nAny p<0.05 above is a confound a model could exploit; mention it in every paper's limitations.\n")

    Path(C.ROOT / "reports").mkdir(exist_ok=True)
    (C.ROOT / "reports" / "qc_report.md").write_text("\n".join(L))
    print("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()
