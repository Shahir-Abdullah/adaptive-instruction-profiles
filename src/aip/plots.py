"""Static figures for the report (matplotlib). Colours follow a validated, CVD-checked palette.

Each profile name owns a fixed categorical slot so its colour never changes between figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from .profiles import PROFILE_NAMES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c22f30"])
PROFILE_COLOR = {n: SERIES[i] for i, n in enumerate(PROFILE_NAMES)}
SET_COLOR = {s: SERIES[i] for i, s in enumerate("ABCD")}
SET_LABEL = {"A": "A: Stage 0 only", "B": "B: + K-means one-hot", "C": "C: + FCM memberships",
             "D": "D: + DBSCAN outlier"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def f1_by_week(summary: pd.DataFrame, path, metric: str = "f1") -> None:
    """Main result: metric against cutoff week, one line per feature set, one panel per model."""
    models = list(summary["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 2.8), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models, strict=True):
        d = summary[summary.model == model]
        for fset in "ABCD":
            s = d[d.feature_set == fset].sort_values("cutoff_week")
            ax.errorbar(s.cutoff_week, s[f"{metric}_mean"], yerr=s[f"{metric}_sd"], color=SET_COLOR[fset],
                        lw=2, marker="o", ms=5, capsize=3, label=SET_LABEL[fset])
        ax.set_title(model.replace("_", " "))
        ax.set_xlabel("cutoff week")
        ax.set_xticks(sorted(summary.cutoff_week.unique()))
    np.atleast_1d(axes)[0].set_ylabel(f"test {metric.upper()} (at-risk class)" if metric != "auc" else "test AUC")
    np.atleast_1d(axes)[-1].legend(loc="lower right", fontsize=7)
    _save(fig, path)


def selection_curves(table: pd.DataFrame, path) -> None:
    t = table[table.m == table.m.mode()[0]] if "m" in table else table
    cols = [("fcm_silhouette", "Silhouette (FCM, higher better)"), ("fcm_db", "Davies-Bouldin (lower better)"),
            ("fcm_pc", "Partition coefficient (higher)"), ("fcm_xb", "Xie-Beni (lower better)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
    for ax, (col, title) in zip(axes, cols, strict=True):
        for i, w in enumerate(sorted(t.cutoff_week.unique())):
            s = t[t.cutoff_week == w]
            ax.plot(s.c, s[col], marker="o", lw=2, ms=5, color=SERIES[i], label=f"week {w}")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("number of profiles c")
        if col == "fcm_xb":
            ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    _save(fig, path)


def profile_radar(centers_z: np.ndarray, names: list[str], features: list[str], path) -> None:
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(111, polar=True)
    for name, c in zip(names, centers_z, strict=True):
        vals = c.tolist() + c[:1].tolist()
        ax.plot(angles, vals, color=PROFILE_COLOR[name], lw=2, label=name)
        ax.fill(angles, vals, color=PROFILE_COLOR[name], alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f.replace("_", " ") for f in features], fontsize=7)
    ax.set_title("Profile centroids (z-scores)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8)
    _save(fig, path)


def profile_heatmap(centers_z: np.ndarray, names: list[str], features: list[str], path) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.2))
    lim = np.abs(centers_z).max()
    im = ax.imshow(centers_z, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(features)), [f.replace("_", " ") for f in features], rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(centers_z.shape[0]):
        for j in range(centers_z.shape[1]):
            ax.text(j, i, f"{centers_z[i, j]:.1f}", ha="center", va="center", fontsize=7, color=INK)
    fig.colorbar(im, ax=ax, label="centroid z-score")
    _save(fig, path)


def projection(Z: np.ndarray, labels: np.ndarray, names: list[str], path, max_points: int = 4000) -> None:
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(0)
    idx = rng.choice(len(Z), size=min(max_points, len(Z)), replace=False)
    P = PCA(n_components=2, random_state=0).fit(Z).transform(Z[idx])
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for k, name in enumerate(names):
        m = labels[idx] == k
        ax.scatter(P[m, 0], P[m, 1], s=8, color=PROFILE_COLOR[name], alpha=0.55, lw=0, label=name)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Students projected on 2 principal components")
    ax.legend(fontsize=7, markerscale=2)
    _save(fig, path)


def som_map(som: dict, names: list[str], path) -> None:
    size = som["size"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    um = np.array(som["u_matrix"])
    im = axes[0].imshow(um, cmap=SEQ)
    axes[0].set_title("SOM U-matrix (distance between neighbours)")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    ax = axes[1]
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)
    cmax = max(c["count"] for c in som["cells"])
    for c in som["cells"]:
        if c["count"] == 0:
            continue
        color = PROFILE_COLOR.get(c.get("dominant"), "#c2c2c2")
        r = 0.45 * np.sqrt(c["count"] / cmax)
        ax.add_patch(plt.Circle((c["col"], c["row"]), max(r, 0.08), color=color))
    for name in names:
        ax.scatter([], [], color=PROFILE_COLOR[name], label=name, s=30)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    ax.set_title("Class map: cell size = students, colour = dominant profile")
    for a in axes:
        a.grid(False)
        a.set_xticks([])
        a.set_yticks([])
    _save(fig, path)


def ward_dendrogram(L: np.ndarray, path, p: int = 30) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    dendrogram(L, truncate_mode="lastp", p=p, ax=ax, color_threshold=None, above_threshold_color=SERIES[0],
               no_labels=True)
    ax.set_title(f"Ward dendrogram (5,000-student sample, last {p} merges)")
    ax.set_ylabel("merge distance")
    ax.grid(axis="x")
    _save(fig, path)


def cocluster_heatmap(block: np.ndarray, skill_names: list[str], sizes_r, sizes_c, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(1.6 * block.shape[1] + 2.5, 0.6 * block.shape[0] + 1.6))
    im = ax.imshow(block, cmap=SEQ, vmin=0.3, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(skill_names)),
                  [f"S{j + 1}: {n[:28]}\n({sizes_c[j]} skills)" for j, n in enumerate(skill_names)],
                  fontsize=7, rotation=20, ha="right")
    ax.set_yticks(range(block.shape[0]), [f"G{i + 1} ({sizes_r[i]} students)" for i in range(block.shape[0])])
    for i in range(block.shape[0]):
        for j in range(block.shape[1]):
            v = block[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > 0.7 else INK)
    ax.grid(False)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="first-try accuracy")
    _save(fig, path)


def confusion(cm: np.ndarray, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 3))
    ax.imshow(cm, cmap=SEQ)
    labels = ["not at risk", "at risk"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="#ffffff" if cm[i, j] > cm.max() / 2 else INK)
    ax.grid(False)
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def importance(imp: pd.DataFrame, path, title: str, top: int = 15) -> None:
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5, 0.28 * len(d) + 1))
    colors = [SERIES[0] if v >= 0 else SERIES[7] for v in d.importance]
    ax.barh(d.feature.str.replace("_", " "), d.importance, color=colors, height=0.7)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y")
    _save(fig, path)


def fairness_bars(fair: pd.DataFrame, path) -> None:
    attrs = list(fair.attribute.unique())
    fig, axes = plt.subplots(1, len(attrs), figsize=(3.3 * len(attrs), 2.6), sharey=True)
    for ax, attr in zip(np.atleast_1d(axes), attrs, strict=True):
        d = fair[fair.attribute == attr]
        x = np.arange(len(d))
        ax.bar(x - 0.2, d.recall, 0.38, color=SERIES[0], label="recall")
        ax.bar(x + 0.2, d.fpr, 0.38, color=SERIES[1], label="false-positive rate")
        ax.set_xticks(x, d.group, fontsize=7)
        ax.set_title(attr.replace("_", " "))
        ax.grid(axis="x")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    _save(fig, path)
