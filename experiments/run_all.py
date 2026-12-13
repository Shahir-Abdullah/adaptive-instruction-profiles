"""Run experiments E1-E7 and write every table and figure into results/.

    python experiments/run_all.py           # full run (5 seeds, 20 bootstrap refits)
    python experiments/run_all.py --quick   # 1 seed, 5 refits: a fast end-to-end check

Main outputs
    results/experiments.csv      one row per run: dataset, cutoff, feature set, model, seed, fold, metrics
    results/e1_selection.csv     validity indices per cutoff week, c and m      (H1)
    results/e2_stability.csv     ARI across bootstrap refits                    (H1)
    results/e3_summary.csv       mean +- sd and 95% bootstrap CI per cell        (H2, H3)
    results/e3_paired.csv        paired bootstrap differences between sets       (H2, H3)
    results/e4_*.csv             same on UCI Student Performance
    results/e5_cocluster.csv     co-clustering methods compared                  (H4)
    results/e6_fairness.csv      recall and FPR by gender, age band, disability
    results/e7_sanity.json       recommender sanity checks
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from aip import config as C
from aip import plots
from aip.cocluster import (
    accuracy_matrix,
    choose_method,
    compare_methods,
    load_assistments,
    residual,
    run_cocluster,
)
from aip.early_warning import MODELS, ProfileFeaturizer, feature_importance, run_split
from aip.evaluate import bootstrap_ci, fairness_table, mean_sd, paired_bootstrap
from aip.features import Preprocessor, build_oulad, build_uci
from aip.final import fit_final, som_summary
from aip.profiles import (
    choose_c,
    dendrogram_gap_k,
    fit_fcm,
    fit_kmeans,
    hdbscan_summary,
    name_profiles,
    selection_table,
    ward_linkage,
)
from aip.recommend import load_library, recommend

warnings.filterwarnings("ignore")
METRICS = ["f1", "recall", "precision", "auc", "fpr", "accuracy"]
PAIRS = [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(obj, name: str) -> None:
    (C.RESULTS / name).write_text(json.dumps(obj, indent=2, default=float))


# ---------------------------------------------------------------------------
# E1 / E2: number of profiles and their stability (H1)
# ---------------------------------------------------------------------------

def e1(seed: int = 0) -> int:
    log("E1: choosing the number of profiles")
    tables, extra = [], {}
    for week in C.CUTOFF_WEEKS:
        df = build_oulad(week)
        tr = df[df.split == "train"]
        Z = Preprocessor(C.OULAD_PROFILE_FEATURES, C.OULAD_LOG_FEATURES).fit(tr).transform(tr)
        ms = C.M_RANGE if week == 4 else (C.FCM_M,)
        for m in ms:
            tables.append(selection_table(Z, C.C_RANGE, seed, m=m).assign(cutoff_week=week))
        L = ward_linkage(Z, seed)
        extra[week] = {"ward_gap_k": dendrogram_gap_k(L), "hdbscan": hdbscan_summary(Z, seed)}
        if week == 4:
            plots.ward_dendrogram(L, C.FIGURES / "dendrogram_ward.png")
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(C.RESULTS / "e1_selection.csv", index=False)
    main = table[(table.cutoff_week == 4) & (table.m == C.FCM_M)]
    c = choose_c(main)
    per_week = {w: choose_c(table[(table.cutoff_week == w) & (table.m == C.FCM_M)]) for w in C.CUTOFF_WEEKS}
    save_json({"c": c, "m": C.FCM_M, "rule": "average rank of silhouette, DB, PC, XB (FCM) and K-means "
               "silhouette at week 4, restricted to c in 3..6", "per_week_choice": per_week,
               "ward_and_hdbscan": extra}, "e1_choice.json")
    plots.selection_curves(table[table.m == C.FCM_M], C.FIGURES / "e1_selection.png")
    log(f"E1: c = {c} (per week {per_week}); Ward gap {[extra[w]['ward_gap_k'] for w in extra]}")
    return c


def e2(c: int, n_boot: int) -> None:
    log("E2: profile stability over bootstrap refits")
    rows = []
    for week in C.CUTOFF_WEEKS:
        df = build_oulad(week)
        tr = df[df.split == "train"]
        Z = Preprocessor(C.OULAD_PROFILE_FEATURES, C.OULAD_LOG_FEATURES).fit(tr).transform(tr)
        ref_f = fit_fcm(Z, c, 0, C.FCM_M).predict(Z)
        ref_k = fit_kmeans(Z, c, 0).predict(Z)
        rng = np.random.default_rng(week)
        for b in range(n_boot):
            idx = rng.integers(0, len(Z), len(Z))
            f = fit_fcm(Z[idx], c, b + 1, C.FCM_M).predict(Z)
            k = fit_kmeans(Z[idx], c, b + 1).predict(Z)
            rows.append({"cutoff_week": week, "boot": b, "fcm_ari": adjusted_rand_score(ref_f, f),
                         "kmeans_ari": adjusted_rand_score(ref_k, k)})
    t = pd.DataFrame(rows)
    t.to_csv(C.RESULTS / "e2_stability.csv", index=False)
    log("E2: " + t.groupby("cutoff_week")[["fcm_ari", "kmeans_ari"]].mean().round(3).to_dict().__repr__())


# ---------------------------------------------------------------------------
# E3: main experiment on OULAD (H2, H3)
# ---------------------------------------------------------------------------

def summarise(rows: pd.DataFrame, preds: dict, y_by_cut: dict, prefix: str) -> pd.DataFrame:
    """mean +- sd over seeds, a 95% bootstrap CI (seed 0) and paired set comparisons."""
    summary = mean_sd(rows, ["cutoff_week", "feature_set", "model"], METRICS)
    cis, paired = [], []
    for (week, fset, model), (p, thr) in preds.items():
        y = y_by_cut[week]
        cis.append({"cutoff_week": week, "feature_set": fset, "model": model,
                    **bootstrap_ci(y, p, thr, C.N_BOOTSTRAP, seed=0)})
    for week in y_by_cut:
        for model in MODELS:
            for a, b in PAIRS:
                if (week, a, model) in preds and (week, b, model) in preds:
                    pa, ta = preds[(week, a, model)]
                    pb, tb = preds[(week, b, model)]
                    paired.append({"cutoff_week": week, "model": model, "base": a, "compare": b,
                                   **paired_bootstrap(y_by_cut[week], pa, ta, pb, tb, C.N_BOOTSTRAP, seed=0)})
    summary = summary.merge(pd.DataFrame(cis), on=["cutoff_week", "feature_set", "model"], how="left")
    summary.to_csv(C.RESULTS / f"{prefix}_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(C.RESULTS / f"{prefix}_paired.csv", index=False)
    return summary


def e3(c: int, seeds) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("E3: feature sets A-D x cutoff weeks x models on OULAD (train 2013, test 2014)")
    rows, preds, y_by_cut, keep = [], {}, {}, {}
    for week in C.CUTOFF_WEEKS:
        df = build_oulad(week)
        tr = df[df.split == "train"].reset_index(drop=True)
        te = df[df.split == "test"].reset_index(drop=True)
        y_by_cut[week] = te["at_risk"].to_numpy()
        for seed in seeds:
            f = ProfileFeaturizer(C.OULAD_PROFILE_FEATURES, C.OULAD_LOG_FEATURES, C.OULAD_BACKGROUND,
                                  c, C.FCM_M, seed)
            out = run_split(tr, te, f, seed=seed, keep_models=(seed == 0))
            for r in out.rows:
                rows.append({"dataset": "OULAD", "cutoff_week": week, "fold": -1, **r})
            if seed == 0:
                for (fset, model), v in out.predictions.items():
                    preds[(week, fset, model)] = v
                keep[week] = (out, te)
            log(f"  week {week} seed {seed} done")
    rows = pd.DataFrame(rows)
    summary = summarise(rows, preds, y_by_cut, "e3")

    # Best model at week 4 (by mean F1 over seeds): confusion matrix, importance and fairness (E6).
    w4 = summary[summary.cutoff_week == 4].sort_values("f1_mean", ascending=False).iloc[0]
    fset, model = w4.feature_set, w4.model
    out, te = keep[4]
    p, thr = out.predictions[(fset, model)]
    cm = confusion_matrix(te["at_risk"], (p >= thr).astype(int))
    plots.confusion(cm, C.FIGURES / "confusion_matrix.png", f"Week 4, set {fset}, {model} (seed 0)")
    imp = feature_importance(out.fitted[(fset, model)], out.featurizer.feature_names(fset))
    imp.to_csv(C.RESULTS / "best_model_importance.csv", index=False)
    plots.importance(imp, C.FIGURES / "feature_importance.png", f"Feature importance: set {fset}, {model}")
    # Logistic regression on set C is the browser model: show its coefficients too.
    lr_imp = feature_importance(out.fitted[("C", "logreg")], out.featurizer.feature_names("C"))
    lr_imp.to_csv(C.RESULTS / "logreg_C_coefficients.csv", index=False)
    plots.importance(lr_imp, C.FIGURES / "logreg_coefficients.png", "Logistic regression (set C) coefficients")
    save_json({"cutoff_week": 4, "feature_set": fset, "model": model, "threshold": thr,
               "confusion_matrix": cm.tolist()}, "best_model.json")

    log("E6: fairness check on the best model")
    groups = te[C.OULAD_FAIRNESS].reset_index(drop=True)
    fair = fairness_table(te["at_risk"].to_numpy(), p, thr, groups)
    fair.to_csv(C.RESULTS / "e6_fairness.csv", index=False)
    plots.fairness_bars(fair, C.FIGURES / "fairness.png")

    for metric in ("f1", "auc", "recall"):
        plots.f1_by_week(summary, C.FIGURES / f"{metric}_by_week.png", metric)
    return rows, summary


# ---------------------------------------------------------------------------
# E4: replication on UCI Student Performance
# ---------------------------------------------------------------------------

def e4(seeds) -> pd.DataFrame:
    log("E4: replication on UCI Student Performance (5-fold stratified CV)")
    df = build_uci()
    Z = Preprocessor(C.UCI_PROFILE_FEATURES, C.UCI_LOG_FEATURES).fit(df).transform(df)
    table = selection_table(Z, C.C_RANGE, 0, sample=len(Z), m=C.FCM_M).assign(cutoff_week=0)
    table.to_csv(C.RESULTS / "e4_selection.csv", index=False)
    c = choose_c(table)
    fcm = fit_fcm(Z, c, 0, C.FCM_M)
    names = name_profiles(fcm.cluster_centers_, C.UCI_PROFILE_FEATURES)
    y = df["at_risk"].to_numpy()
    rows = []
    oof = {}
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr_i, te_i) in enumerate(skf.split(df, y)):
            tr, te = df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)
            f = ProfileFeaturizer(C.UCI_PROFILE_FEATURES, C.UCI_LOG_FEATURES, C.UCI_BACKGROUND, c, C.FCM_M, seed)
            out = run_split(tr, te, f, seed=seed)
            for r in out.rows:
                rows.append({"dataset": "UCI", "cutoff_week": 0, "fold": fold, **r})
            if seed == 0:
                # Out-of-fold scores, shifted so each fold's tuned threshold maps to 0.5.
                for key, (p, thr) in out.predictions.items():
                    oof.setdefault(key, np.zeros(len(df)))[te_i] = np.clip(p - thr + 0.5, 0, 1)
    rows = pd.DataFrame(rows)
    per_seed = rows.groupby(["cutoff_week", "feature_set", "model", "seed"])[METRICS].mean().reset_index()
    preds = {(0, fs, m): (v, 0.5) for (fs, m), v in oof.items()}
    summarise(per_seed, preds, {0: y}, "e4")
    save_json({"c": c, "names": names}, "e4_profiles.json")
    log(f"E4: UCI c = {c} {names}")
    return rows


# ---------------------------------------------------------------------------
# E5: co-clustering on ASSISTments (H4)
# ---------------------------------------------------------------------------

def e5(n_boot: int) -> None:
    log("E5: student x skill co-clustering on ASSISTments")
    acc, answers = accuracy_matrix(load_assistments())
    A = acc.to_numpy()
    table = compare_methods(A, range(3, 7), 0, n_boot)
    table.to_csv(C.RESULTS / "e5_cocluster.csv", index=False)
    method, k = choose_method(table)
    res = run_cocluster(method, k, acc, answers)
    names = res.group_names()
    sizes_r = np.bincount(res.student_groups, minlength=k).tolist()
    sizes_c = np.bincount(res.skill_groups, minlength=k).tolist()
    plots.cocluster_heatmap(res.block_accuracy, names, sizes_r, sizes_c, C.FIGURES / "cocluster_heatmap.png",
                            f"Student groups x skill groups ({method.replace('_', ' ')}, k={k})")
    km = run_cocluster("kmeans_rows_cols", k, acc, answers)
    plots.cocluster_heatmap(km.block_accuracy, km.group_names(), np.bincount(km.student_groups, minlength=k),
                            np.bincount(km.skill_groups, minlength=k), C.FIGURES / "cocluster_kmeans_heatmap.png",
                            f"Baseline: K-means on rows and columns (k={k})")
    R = residual(A)
    res_block = np.array([[R[np.ix_(res.student_groups == i, res.skill_groups == j)].mean()
                           for j in range(k)] for i in range(k)])
    skills = pd.DataFrame({"skill": res.skills, "skill_group": res.skill_groups,
                           "answers": [int(answers[s]) for s in res.skills],
                           "accuracy": A.mean(axis=0)}).sort_values(["skill_group", "answers"],
                                                                   ascending=[True, False])
    skills.to_csv(C.RESULTS / "e5_skill_groups.csv", index=False)
    save_json({
        "method": method, "k": k, "n_students": int(A.shape[0]), "n_skills": int(A.shape[1]),
        "overall_accuracy": float(A.mean()), "skill_group_names": names,
        "student_group_sizes": sizes_r, "skill_group_sizes": sizes_c,
        "block_accuracy": res.block_accuracy.round(4).tolist(), "block_residual": res_block.round(4).tolist(),
        "weak_skill_groups": {str(i): v for i, v in res.weak_skill_groups().items()},
        "skill_group_accuracy": [float(A[:, res.skill_groups == j].mean()) for j in range(k)],
    }, "e5_blocks.json")
    log(f"E5: chose {method} k={k}")


# ---------------------------------------------------------------------------
# E7: recommender sanity checks
# ---------------------------------------------------------------------------

def e7() -> None:
    log("E7: recommender sanity checks")
    lib = load_library()
    neutral = {"type": "TMA", "difficulty": "medium", "due_days": 10}
    tops = {}
    for p in lib.profiles:
        u = {q: float(q == p) for q in lib.profiles}
        tops[p] = [c["id"] for c in recommend(lib, u, 0.3, {}, neutral)]
    names = list(tops)
    jacc = {f"{a} | {b}": len(set(tops[a]) & set(tops[b])) / len(set(tops[a]) | set(tops[b]))
            for i, a in enumerate(names) for b in names[i + 1:]}
    u_mix = {p: 1 / len(names) for p in names}
    args = (lib, u_mix, 0.7, {"mean_days_late": 3, "click_slope": -0.4}, {"type": "TMA", "difficulty": "hard",
                                                                          "due_days": 2})
    deterministic = all(recommend(*args) == recommend(*args) for _ in range(20))
    low = [c["id"] for c in recommend(lib, u_mix, 0.1, {}, neutral, top_k=27)]
    high = [c["id"] for c in recommend(lib, u_mix, 0.95, {}, neutral, top_k=27)]
    risk_cards = [c["id"] for c in lib.cards if "high_risk" in c["needs"]]
    rank_shift = {cid: low.index(cid) - high.index(cid) for cid in risk_cards}
    out = {
        "top5_by_pure_profile": tops,
        "mean_pairwise_jaccard": float(np.mean(list(jacc.values()))),
        "pairwise_jaccard": jacc,
        "distinct_top5_sets": len({tuple(sorted(v)) for v in tops.values()}),
        "deterministic": deterministic,
        "high_risk_cards_move_up_when_risk_rises": all(v >= 0 for v in rank_shift.values()),
        "high_risk_rank_shift": rank_shift,
    }
    save_json(out, "e7_sanity.json")
    log(f"E7: distinct sets {out['distinct_top5_sets']}/{len(names)}, mean Jaccard "
        f"{out['mean_pairwise_jaccard']:.2f}, deterministic {deterministic}")


# ---------------------------------------------------------------------------
# Profile figures from the final week-4 model
# ---------------------------------------------------------------------------

def profile_figures(c: int) -> None:
    log("Figures: profiles, projection and SOM (final week-4 model)")
    fm = fit_final(4, c)
    centers = fm.featurizer.fcm_.cluster_centers_
    plots.profile_radar(centers, fm.names, C.OULAD_PROFILE_FEATURES, C.FIGURES / "profile_radar.png")
    plots.profile_heatmap(centers, fm.names, C.OULAD_PROFILE_FEATURES, C.FIGURES / "profile_centroids.png")
    parts = fm.parts(fm.train)
    plots.projection(parts["Z"], parts["U"].argmax(axis=1), fm.names, C.FIGURES / "projection_pca.png")
    plots.som_map(som_summary(fm), fm.names, C.FIGURES / "som_map.png")
    from aip.final import profile_summary

    profile_summary(fm, fm.train).to_csv(C.RESULTS / "profiles_week4.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed and 5 bootstrap refits")
    ap.add_argument("--only", nargs="*", help="subset of e1 e2 e3 e4 e5 e7 figs")
    args = ap.parse_args()
    seeds = (0,) if args.quick else C.SEEDS
    n_boot = 5 if args.quick else C.N_STABILITY
    only = set(args.only or ["e1", "e2", "e3", "e4", "e5", "e7", "figs"])
    C.RESULTS.mkdir(exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    c = e1() if "e1" in only else json.loads((C.RESULTS / "e1_choice.json").read_text())["c"]
    if "e2" in only:
        e2(c, n_boot)
    frames = []
    if "e3" in only:
        frames.append(e3(c, seeds)[0])
    if "e4" in only:
        frames.append(e4(seeds))
    if frames and {"e3", "e4"} <= only:
        pd.concat(frames, ignore_index=True).to_csv(C.RESULTS / "experiments.csv", index=False)
    if "e5" in only:
        e5(n_boot)
    if "e7" in only:
        e7()
    if "figs" in only:
        profile_figures(c)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
