"""Write the browser model and the pre-aggregated dashboard data into site/public/.

    python scripts/export_for_web.py      (run experiments/run_all.py first)

site/public/model/model.json   scaler, FCM centres and m, logistic-regression weights, slider mapping,
                               presets, instruction cards, relevance table and scoring rules
site/public/model/test_vectors.json   synthetic students with the expected Python outputs; the site's
                               test suite checks that the TypeScript code reproduces them
site/public/data/*.json        aggregated statistics only - never an individual student row
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aip import config as C  # noqa: E402
from aip.fcm import memberships  # noqa: E402
from aip.features import oulad_weekly_clicks  # noqa: E402
from aip.final import FinalModel, chosen_c, fit_final, profile_summary, som_summary  # noqa: E402
from aip.recommend import load_library, recommend  # noqa: E402

warnings.filterwarnings("ignore")
MODEL_DIR = C.SITE_PUBLIC / "model"
DATA_DIR = C.SITE_PUBLIC / "data"
MIN_GROUP = 20  # suppress any aggregate over fewer students than this

VISIBLE = ["mean_score", "n_submitted", "mean_days_late", "total_clicks", "active_days", "click_slope"]
HIDDEN = [f for f in C.OULAD_PROFILE_FEATURES if f not in VISIBLE]
TRENDS = {"falling": 0.15, "flat": 0.5, "rising": 0.85}


def r(x, nd=4):
    """Round floats (recursively) so the JSON stays small and stable."""
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [r(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), nd)
    if isinstance(x, float | np.floating):
        return None if math.isnan(x) else round(float(x), nd)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write(path: Path, obj, nd: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r(obj, nd), separators=(",", ":")))
    print(f"  {path.relative_to(C.ROOT)}  ({path.stat().st_size / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Slider inputs -> full feature vector (mirrored in site/src/lib/model.ts)
# ---------------------------------------------------------------------------

def sliders_to_raw(s: dict, wk: dict) -> np.ndarray:
    """Demo inputs -> raw visible features, then hidden features from the exported linear map."""
    week = s["week"]
    vis = {
        "mean_score": s["mean_score"],
        "n_submitted": s["n_submitted"],
        "mean_days_late": s["mean_days_late"],
        "total_clicks": s["weekly_clicks"] * week,
        "active_days": s["active_days_week"] * week,
        "click_slope": wk["trend_values"][s["trend"]],
    }
    pre = wk["pre"]
    idx = {f: i for i, f in enumerate(pre["columns"])}
    zvis = np.array([_z(vis[f], f, pre, idx) for f in VISIBLE])
    zhid = np.array(wk["hidden_map"]["coef"]) @ zvis + np.array(wk["hidden_map"]["intercept"])
    z = np.zeros(len(pre["columns"]))
    for f, v in zip(VISIBLE, zvis, strict=True):
        z[idx[f]] = v
    for f, v in zip(HIDDEN, zhid, strict=True):
        z[idx[f]] = v
    return z


def _z(v: float, f: str, pre: dict, idx: dict) -> float:
    j = idx[f]
    x = math.log1p(max(v, 0)) if f in pre["log_columns"] else v
    return (x - pre["mean"][j]) / pre["scale"][j]


def predict_from_z(z: np.ndarray, wk: dict) -> dict:
    centers = np.array(wk["fcm"]["centers"])
    u = memberships(z[None, :], centers, wk["fcm"]["m"])[0]
    d = float(np.sqrt(((centers - z) ** 2).sum(axis=1)).min())
    bg = np.array(wk["background"]["default_z"])
    x = np.concatenate([z, bg, u])
    lr = wk["logreg"]
    logit = float(np.dot(lr["coef"], x) + lr["intercept"])
    contrib = np.array(lr["coef"]) * x
    return {"u": u, "risk": 1 / (1 + math.exp(-logit)), "nearest_distance": d,
            "outlier": d > wk["outlier"]["distance_threshold"], "contrib": contrib}


# ---------------------------------------------------------------------------
# Per-week browser model
# ---------------------------------------------------------------------------

def week_model(fm: FinalModel) -> dict:
    f = fm.featurizer
    pre, bg = f.pre_, f.bg_
    tr = fm.train
    Z = pre.transform(tr)
    week = fm.week
    centers = f.fcm_.cluster_centers_
    idx = {c: i for i, c in enumerate(pre.columns)}

    # Hidden features predicted from the visible ones (conditional mean, fitted on training rows).
    vis_j = [idx[v] for v in VISIBLE]
    hid_j = [idx[h] for h in HIDDEN]
    lin = LinearRegression().fit(Z[:, vis_j], Z[:, hid_j])
    hidden_r2 = lin.score(Z[:, vis_j], Z[:, hid_j])

    # Outlier proxy for the browser: distance to the nearest centre above the training 97.5th percentile.
    d_train = np.sqrt(((Z[:, None, :] - centers[None]) ** 2).sum(axis=2)).min(axis=1)
    thr = float(np.percentile(d_train, 97.5))
    Zte = pre.transform(fm.test)
    d_test = np.sqrt(((Zte[:, None, :] - centers[None]) ** 2).sum(axis=2)).min(axis=1)
    agree = float(((d_test > thr) == f.dbscan_.is_outlier(Zte)).mean())

    trend_values = {k: float(np.quantile(tr["click_slope"], q)) for k, q in TRENDS.items()}
    U = f.fcm_.predict_proba(Z)
    lab = U.argmax(axis=1)
    raw = tr.assign(weekly_clicks=tr.total_clicks / week, active_days_week=tr.active_days / week)
    slider_cols = ["mean_score", "n_submitted", "mean_days_late", "weekly_clicks", "active_days_week"]
    ranges = {
        "mean_score": [0, 100, 1],
        "n_submitted": [0, int(max(1, tr.n_submitted.quantile(0.99))), 1],
        "mean_days_late": [0, 15, 0.5],
        "weekly_clicks": [0, int(math.ceil(raw.weekly_clicks.quantile(0.98) / 10) * 10), 5],
        "active_days_week": [0, 7, 0.5],
    }

    presets, dists = [], []
    for k, name in enumerate(fm.names):
        # Preset = the profile's median student (aggregate, not a real row): gives a realistic blend.
        g = raw[lab == k]
        med = g[["mean_score", "n_submitted", "mean_days_late", "weekly_clicks", "active_days_week", "click_slope"]].median()
        trend = min(trend_values, key=lambda t: abs(trend_values[t] - med["click_slope"]))
        presets.append({
            "name": name,
            "inputs": {
                "mean_score": round(float(np.clip(med["mean_score"], 0, 100))) if not np.isnan(med["mean_score"])
                else round(float(pre.median_[idx["mean_score"]])),
                "n_submitted": int(np.clip(round(med["n_submitted"]), 0, ranges["n_submitted"][1])),
                "mean_days_late": round(float(np.clip(med["mean_days_late"], 0, 15)) * 2) / 2,
                "weekly_clicks": int(round(med["weekly_clicks"] / 5) * 5),
                "active_days_week": round(float(np.clip(med["active_days_week"], 0, 7)) * 2) / 2,
                "trend": trend,
            },
        })
        dists.append({
            "name": name,
            "mean": {s: float(g[s].mean()) for s in slider_cols},
            "sd": {s: float(g[s].std()) for s in slider_cols},
            "trend_share": {t: float(v) for t, v in
                            pd.cut(g.click_slope, [-np.inf, (trend_values["falling"] + trend_values["flat"]) / 2,
                                                   (trend_values["flat"] + trend_values["rising"]) / 2, np.inf],
                                   labels=list(TRENDS)).value_counts(normalize=True).items()},
        })

    bg_default_raw = bg.median_
    lr = fm.logreg
    return {
        "week": week,
        "n_train": len(tr),
        "pre": {"columns": pre.columns, "log_columns": pre.log_columns, "median": pre.median_,
                "mean": pre.mean_, "scale": pre.scale_},
        "background": {"columns": bg.columns, "default_raw": bg_default_raw,
                       "default_z": (bg_default_raw - bg.mean_) / bg.scale_},
        "fcm": {"m": f.fcm_.m, "centers": centers},
        "profile_names": fm.names,
        "outlier": {"distance_threshold": thr, "percentile": 97.5, "agreement_with_dbscan_test": agree,
                    "dbscan_eps": f.dbscan_.eps, "dbscan_min_pts": f.dbscan_.min_pts},
        "logreg": {"feature_names": fm.feature_names, "coef": lr.coef_[0], "intercept": float(lr.intercept_[0])},
        "hidden_map": {"visible": VISIBLE, "hidden": HIDDEN, "coef": lin.coef_, "intercept": lin.intercept_,
                       "r2": hidden_r2},
        "trend_values": trend_values,
        "slider_ranges": ranges,
        "presets": presets,
        "distributions": dists,
    }


# ---------------------------------------------------------------------------
# Dashboard aggregates
# ---------------------------------------------------------------------------

def profiles_data(fms: dict[int, FinalModel]) -> dict:
    out = {}
    for week, fm in fms.items():
        both = pd.concat([fm.train, fm.test], ignore_index=True)
        summ = profile_summary(fm, both)
        lab = fm.parts(both)["U"].argmax(axis=1)
        both = both.assign(profile=[fm.names[i] for i in lab])
        by_mp = []
        for (mod, pres), g in both.groupby(["code_module", "code_presentation"]):
            if len(g) < MIN_GROUP:
                continue
            counts = g.profile.value_counts()
            by_mp.append({"module": mod, "presentation": pres, "n": len(g),
                          "counts": {n: int(counts.get(n, 0)) for n in fm.names},
                          "at_risk_rate": float(g.at_risk.mean())})
        out[str(week)] = {
            "names": fm.names,
            "features": C.OULAD_PROFILE_FEATURES,
            "centroids_z": fm.featurizer.fcm_.cluster_centers_,
            "profiles": [
                {"name": n, "n": int(row.n), "share": float(row.share), "at_risk_rate": float(row.at_risk_rate),
                 "mean_max_membership": float(row.mean_max_membership),
                 "means": {f: float(row[f]) for f in C.OULAD_PROFILE_FEATURES}}
                for n, row in summ.iterrows()
            ],
            "by_module_presentation": by_mp,
        }
    return out


def engagement_data(fm: FinalModel) -> dict:
    weekly = oulad_weekly_clicks()
    both = pd.concat([fm.train, fm.test], ignore_index=True)
    lab = fm.parts(both)["U"].argmax(axis=1)
    keys = both.set_index(["code_module", "code_presentation", "id_student"]).index
    W = weekly.reindex(keys, fill_value=0).to_numpy(float)
    series = {}
    for k, n in enumerate(fm.names):
        m = lab == k
        series[n] = {"mean": W[m].mean(axis=0), "median": np.median(W[m], axis=0), "n": int(m.sum())}
    modules = {}
    for mod in sorted(both.code_module.unique()):
        mm = (both.code_module == mod).to_numpy()
        modules[mod] = {n: W[mm & (lab == k)].mean(axis=0) if (mm & (lab == k)).sum() >= MIN_GROUP else None
                        for k, n in enumerate(fm.names)}
    return {"profiled_at_week": fm.week, "weeks": list(range(W.shape[1])), "series": series, "by_module": modules}


def class_mode_data(fm: FinalModel) -> list[dict]:
    """Per module-presentation in the test year: profile mix, mean risk and mean signals."""
    te = fm.test
    U = fm.parts(te)["U"]
    risk = fm.risk(te)
    rows = []
    for (mod, pres), g in te.groupby(["code_module", "code_presentation"]):
        if len(g) < MIN_GROUP:
            continue
        ii = g.index.to_numpy()
        rows.append({
            "module": mod, "presentation": pres, "n": len(g),
            "memberships": dict(zip(fm.names, U[ii].mean(axis=0), strict=True)),
            "mean_risk": float(risk[ii].mean()),
            "share_high_risk": float((risk[ii] >= 0.5).mean()),
            "signals": {
                "mean_score": float(g.mean_score.mean()),
                "mean_days_late": float(g.mean_days_late.mean()),
                "click_slope": float(g.click_slope.mean()),
                "active_days_week": float(g.active_days.mean() / fm.week),
            },
        })
    return rows


def read_csv(name: str) -> list[dict]:
    p = C.RESULTS / name
    return pd.read_csv(p).replace({np.nan: None}).to_dict(orient="records") if p.exists() else []


def read_json(name: str):
    p = C.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------
# Test vectors shared with the TypeScript code
# ---------------------------------------------------------------------------

def test_vectors(model: dict) -> list[dict]:
    lib = load_library()
    blocks = model["skill_groups"]
    cases = []
    rng = np.random.default_rng(42)
    for week in C.CUTOFF_WEEKS:
        wk = model["weeks"][str(week)]
        inputs = [dict(p["inputs"]) for p in wk["presets"]]
        for _ in range(3):  # synthetic random students, never real rows
            inputs.append({
                "mean_score": int(rng.integers(20, 100)), "n_submitted": int(rng.integers(0, 3)),
                "mean_days_late": float(rng.integers(0, 10)), "weekly_clicks": int(rng.integers(0, 300)),
                "active_days_week": float(rng.integers(0, 14)) / 2, "trend": str(rng.choice(list(TRENDS))),
            })
        for i, inp in enumerate(inputs):
            inp = inp | {"week": week}
            assignment = {"type": ["TMA", "CMA", "Exam"][i % 3], "difficulty": ["easy", "medium", "hard"][i % 3],
                          "due_days": [2, 7, 14][i % 3]}
            sg = blocks[i % len(blocks)]
            z = sliders_to_raw(inp, wk)
            pred = predict_from_z(z, wk)
            u = dict(zip(wk["profile_names"], pred["u"], strict=True))
            signals = {"mean_score": inp["mean_score"], "mean_days_late": inp["mean_days_late"],
                       "click_slope": wk["trend_values"][inp["trend"]],
                       "active_days_week": inp["active_days_week"], "outlier": float(pred["outlier"])}
            rec = recommend(lib, u, pred["risk"], signals, assignment,
                            {"name": sg["name"], "accuracy": sg["accuracy"],
                             "overall_accuracy": model["overall_accuracy"]})
            cases.append({
                "inputs": inp, "assignment": assignment, "skill_group": i % len(blocks),
                "expected": {"z": z, "memberships": pred["u"], "risk": pred["risk"],
                             "outlier": bool(pred["outlier"]), "top_ids": [c["id"] for c in rec],
                             "scores": [c["score"] for c in rec]},
            })
    return cases


# ---------------------------------------------------------------------------

def og_image(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aip.plots import SET_COLOR, SET_LABEL

    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor="#ffffff")
    fig.text(0.05, 0.86, "Adaptive Instruction from Student Profiles", fontsize=30, color="#191919", weight="bold")
    fig.text(0.05, 0.79, "Fuzzy student profiles  →  early warning  →  an instruction sheet for each student",
             fontsize=16, color="#666666")
    ax = fig.add_axes([0.07, 0.12, 0.55, 0.58])
    d = summary[summary.model == "logreg"]
    for fs in "ABCD":
        s = d[d.feature_set == fs].sort_values("cutoff_week")
        ax.plot(s.cutoff_week, s.auc_mean, marker="o", lw=3, ms=8, color=SET_COLOR[fs], label=SET_LABEL[fs])
    ax.set_xlabel("cutoff week", fontsize=13)
    ax.set_ylabel("test AUC (OULAD, logistic regression)", fontsize=12)
    ax.set_xticks(sorted(d.cutoff_week.unique()))
    ax.legend(fontsize=11)
    fig.text(0.68, 0.55, "Interactive demo\nruns in your browser", fontsize=22, color="#257de0", weight="bold")
    fig.text(0.68, 0.40, "OULAD · UCI Student Performance\n· ASSISTments 2009-10", fontsize=14, color="#666666")
    fig.text(0.68, 0.22, "Research demo on public datasets,\nnot for decisions about real students.",
             fontsize=12, color="#666666", style="italic")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    c = chosen_c()
    print(f"Fitting final models (c = {c}, m = {C.FCM_M}) ...")
    fms = {w: fit_final(w, c) for w in C.CUTOFF_WEEKS}
    lib = load_library()
    blocks = read_json("e5_blocks.json")
    skill_table = pd.read_csv(C.RESULTS / "e5_skill_groups.csv")
    skill_groups = [
        {"id": j, "name": name, "accuracy": blocks["skill_group_accuracy"][j],
         "skills": skill_table[skill_table.skill_group == j].skill.tolist()}
        for j, name in enumerate(blocks["skill_group_names"])
    ]
    model = {
        "version": 1,
        "generated": date.today().isoformat(),
        "n_profiles": c,
        "profile_features": C.OULAD_PROFILE_FEATURES,
        "weeks": {str(w): week_model(fm) for w, fm in fms.items()},
        "cards": lib.cards,
        "relevance": lib.relevance,
        "rules": lib.rules,
        "skill_groups": skill_groups,
        "overall_accuracy": blocks["overall_accuracy"],
    }
    print("Writing site/public/model ...")
    # Model parameters keep 8 decimals; the test vectors are computed from exactly what the browser loads.
    model = json.loads(json.dumps(r(model, 8)))
    write(MODEL_DIR / "model.json", model, nd=8)
    write(MODEL_DIR / "test_vectors.json", test_vectors(model), nd=8)

    print("Writing site/public/data ...")
    write(DATA_DIR / "profiles.json", profiles_data(fms))
    write(DATA_DIR / "som.json", som_summary(fms[4], min_count=MIN_GROUP))
    write(DATA_DIR / "engagement.json", engagement_data(fms[4]))
    write(DATA_DIR / "class_mode.json", {str(w): class_mode_data(fm) for w, fm in fms.items()})
    write(DATA_DIR / "early_warning.json", {
        "oulad": read_csv("e3_summary.csv"), "oulad_paired": read_csv("e3_paired.csv"),
        "uci": read_csv("e4_summary.csv"), "uci_paired": read_csv("e4_paired.csv"),
        "best_model": read_json("best_model.json"),
        "importance": read_csv("best_model_importance.csv")[:15],
        "logreg_coefficients": read_csv("logreg_C_coefficients.csv")[:15],
        "uci_profiles": read_json("e4_profiles.json"),
    })
    write(DATA_DIR / "cocluster.json", {**blocks, "skill_groups": skill_groups,
                                         "comparison": read_csv("e5_cocluster.csv")})
    write(DATA_DIR / "fairness.json", read_csv("e6_fairness.csv"))
    e2 = pd.read_csv(C.RESULTS / "e2_stability.csv")
    write(DATA_DIR / "selection.json", {
        "table": read_csv("e1_selection.csv"), "choice": read_json("e1_choice.json"),
        "stability": e2.groupby("cutoff_week")[["fcm_ari", "kmeans_ari"]].agg(["mean", "std"])
        .pipe(lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index()
        .to_dict(orient="records"),
    })
    write(DATA_DIR / "sanity.json", read_json("e7_sanity.json"))
    write(DATA_DIR / "meta.json", {
        "generated": date.today().isoformat(),
        "oulad": {w: {"train": len(fm.train), "test": len(fm.test),
                      "at_risk_rate": float(pd.concat([fm.train, fm.test]).at_risk.mean())}
                  for w, fm in fms.items()},
        "uci_students": 649,
        "assistments": {"students": blocks["n_students"], "skills": blocks["n_skills"]},
    })
    og_image(pd.read_csv(C.RESULTS / "e3_summary.csv"), C.SITE_PUBLIC / "og-image.png")
    print("Done.")


if __name__ == "__main__":
    main()
