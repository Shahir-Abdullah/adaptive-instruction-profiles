"""Generate LaTeX tables for the report from results/ (keeps the paper in sync with the experiments).

    python scripts/make_report_tables.py   ->  report/tables/*.tex
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "tables"
MODEL = {"logreg": "LR", "random_forest": "RF", "lightgbm": "LGBM"}


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def write(name: str, body: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(body)
    print("wrote", (OUT / name).relative_to(ROOT))


def main_table() -> None:
    s = pd.read_csv(RES / "e3_summary.csv")
    rows = []
    for (w, m), g in s.groupby(["cutoff_week", "model"], sort=True):
        best_auc = g.auc_mean.max()
        for _, r in g.sort_values("feature_set").iterrows():
            auc = f"{f(r.auc_mean)}$\\pm${f(r.auc_sd)}"
            if r.auc_mean == best_auc:
                auc = f"\\textbf{{{auc}}}"
            rows.append(f"{w} & {MODEL[m]} & {r.feature_set} & {f(r.f1_mean)}$\\pm${f(r.f1_sd)} & "
                        f"{f(r.recall_mean)} & {auc} & [{f(r.auc_lo)}, {f(r.auc_hi)}] \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    write("e3_main.tex", "\n".join([
        "\\begin{table*}[t]\\centering",
        "\\caption{E3: early warning on OULAD (train 2013, test 2014). Mean$\\pm$SD over 5 seeds; "
        "AUC 95\\% bootstrap CI for seed 0. Best AUC per week and model in bold.}",
        "\\label{tab:e3}\\small",
        "\\begin{tabular}{rllcccc}\\toprule",
        "Week & Model & Set & F1 & Recall & AUC & AUC 95\\% CI \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table*}",
    ]))


def paired_table(prefix: str, label: str, caption: str) -> None:
    p = pd.read_csv(RES / f"{prefix}_paired.csv")
    p = p[p.model == "logreg"]
    rows = []
    for _, r in p.iterrows():
        def cell(d, lo, hi):
            txt = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            return f"\\textbf{{{txt}}}" if lo > 0 or hi < 0 else txt
        wk = r.cutoff_week if prefix == "e3" else "--"
        rows.append(f"{wk} & {r.compare}$-${r.base} & {cell(r.d_f1, r.d_f1_lo, r.d_f1_hi)} & "
                    f"{cell(r.d_auc, r.d_auc_lo, r.d_auc_hi)} \\\\")
    write(f"{prefix}_paired.tex", "\n".join([
        "\\begin{table}[t]\\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}\\footnotesize",
        "\\begin{tabular}{rlcc}\\toprule",
        "Week & Comparison & $\\Delta$F1 [95\\% CI] & $\\Delta$AUC [95\\% CI] \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table}",
    ]))


def uci_table() -> None:
    s = pd.read_csv(RES / "e4_summary.csv")
    rows = [f"{MODEL[r.model]} & {r.feature_set} & {f(r.f1_mean)}$\\pm${f(r.f1_sd)} & {f(r.recall_mean)} & "
            f"{f(r.auc_mean)}$\\pm${f(r.auc_sd)} \\\\" for _, r in s.sort_values(["model", "feature_set"]).iterrows()]
    write("e4_uci.tex", "\n".join([
        "\\begin{table}[t]\\centering",
        "\\caption{E4: replication on UCI Student Performance (5-fold stratified CV, 5 seeds).}",
        "\\label{tab:e4}\\footnotesize",
        "\\begin{tabular}{llccc}\\toprule",
        "Model & Set & F1 & Recall & AUC \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table}",
    ]))


def profiles_table() -> None:
    p = pd.read_csv(RES / "profiles_week4.csv")
    rows = [f"{r.profile} & {r.share * 100:.0f}\\% & {r.mean_score:.0f} & {r.n_submitted:.2f} & {r.mean_days_late:.2f} & "
            f"{r.total_clicks:.0f} & {r.active_days:.1f} & {r.days_since_last:.1f} & {r.at_risk_rate * 100:.0f}\\% \\\\"
            for _, r in p.iterrows()]
    write("profiles.tex", "\n".join([
        "\\begin{table*}[t]\\centering",
        "\\caption{Week-4 profiles (FCM, training year): share of students, mean raw features and fail/withdraw rate.}",
        "\\label{tab:profiles}\\small",
        "\\begin{tabular}{lrrrrrrrr}\\toprule",
        "Profile & Share & Score & Submitted & Days late & Clicks & Active days & Days since last & At risk \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table*}",
    ]))


def selection_table() -> None:
    t = pd.read_csv(RES / "e1_selection.csv")
    t = t[(t.cutoff_week == 4)]
    rows = [f"{r.m:.1f} & {int(r.c)} & {f(r.fcm_silhouette)} & {f(r.fcm_db)} & {f(r.fcm_pc)} & "
            f"{(f'{r.fcm_xb:.2f}' if r.fcm_xb < 1e3 else f'{r.fcm_xb:.1e}')} & {f(r.km_silhouette)} \\\\"
            for _, r in t.iterrows()]
    write("e1_selection.tex", "\n".join([
        "\\begin{table}[t]\\centering",
        "\\caption{E1: validity indices at week 4 for fuzzifier $m$ and number of profiles $c$.}",
        "\\label{tab:e1}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{rrccccc}\\toprule",
        "$m$ & $c$ & Sil. & DB & PC & XB & KM sil. \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table}",
    ]))


def cocluster_table() -> None:
    t = pd.read_csv(RES / "e5_cocluster.csv")
    rows = [f"{r.method.replace('_', ' ')} & {r.k} & {f(r.contrast)} & {f(r.interaction_contrast)} & "
            f"{f(r.skill_ari_mean, 2)}$\\pm${f(r.skill_ari_sd, 2)} & {r.empty_skill_groups} \\\\" for _, r in t.iterrows()]
    write("e5_cocluster.tex", "\n".join([
        "\\begin{table}[t]\\centering",
        "\\caption{E5: co-clustering methods on ASSISTments. Interaction = contrast after removing student and skill main effects; "
        "ARI over 20 bootstrap refits.}",
        "\\label{tab:e5}\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lrcccr}\\toprule",
        "Method & $k$ & Contrast & Interaction & Skill ARI & Empty \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table}",
    ]))


def fairness_table() -> None:
    t = pd.read_csv(RES / "e6_fairness.csv")
    best = json.loads((RES / "best_model.json").read_text())
    def esc(g: str) -> str:
        return g.replace("<=", "$\\leq$").replace("%", "\\%")

    rows = [f"{r.attribute.replace('_', ' ')} & {esc(str(r.group))} & {r.n:,} & "
            f"{r.base_rate * 100:.0f}\\% & {r.recall * 100:.1f}\\% & {r.fpr * 100:.1f}\\% \\\\" for _, r in t.iterrows()]
    write("e6_fairness.tex", "\n".join([
        "\\begin{table}[t]\\centering",
        f"\\caption{{E6: fairness of the best week-4 model (set {best['feature_set']}, "
        f"{MODEL[best['model']]}) on the 2014 test year.}}",
        "\\label{tab:e6}\\footnotesize",
        "\\begin{tabular}{llrrrr}\\toprule",
        "Attribute & Group & $n$ & Base rate & Recall & FPR \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table}",
    ]))


if __name__ == "__main__":
    main_table()
    paired_table("e3", "tab:paired", "Paired bootstrap differences on OULAD for logistic regression "
                 "(1,000 resamples). Bold: CI excludes zero.")
    paired_table("e4", "tab:paired_uci", "Paired bootstrap differences on UCI (logistic regression, out-of-fold).")
    uci_table()
    profiles_table()
    selection_table()
    cocluster_table()
    fairness_table()
