"""Topic layer: ASSISTments student x skill co-clustering (H4).

The matrix holds the error rate (1 - share of first attempts correct) so that a
dense co-cluster reads directly as "this student group is weak on this skill group".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, SpectralBiclustering, SpectralCoclustering
from sklearn.metrics import adjusted_rand_score

from . import config as C


def load_assistments() -> pd.DataFrame:
    df = pd.read_csv(
        C.ASSIST_FILE,
        usecols=["user_id", "problem_id", "skill_name", "correct", "original", "attempt_count", "hint_count"],
        encoding="latin-1",
        low_memory=False,
    )
    # Main problems only (scaffolding sub-questions are not independent first attempts).
    df = df[(df["original"] == 1) & df["skill_name"].notna()]
    return df


def accuracy_matrix(df: pd.DataFrame, min_skill: int = C.MIN_SKILL_ANSWERS,
                    min_student: int = C.MIN_STUDENT_SKILLS) -> tuple[pd.DataFrame, pd.Series]:
    """Student x skill share of first attempts correct; gaps filled with the skill mean.

    Filters are applied repeatedly until both hold (removing students can drop a skill below threshold).
    Returns (matrix, answers per skill).
    """
    while True:
        counts = df.groupby("skill_name").size()
        df = df[df["skill_name"].isin(counts[counts >= min_skill].index)]
        per_student = df.groupby("user_id")["skill_name"].nunique()
        df2 = df[df["user_id"].isin(per_student[per_student >= min_student].index)]
        if len(df2) == len(df):
            break
        df = df2
    acc = df.pivot_table(index="user_id", columns="skill_name", values="correct", aggfunc="mean")
    acc = acc.fillna(acc.mean(axis=0))
    return acc, df.groupby("skill_name").size()


def block_means(A: np.ndarray, rows: np.ndarray, cols: np.ndarray, k_r: int, k_c: int) -> np.ndarray:
    M = np.full((k_r, k_c), np.nan)
    for i in range(k_r):
        for j in range(k_c):
            sub = A[np.ix_(rows == i, cols == j)]
            if sub.size:
                M[i, j] = sub.mean()
    return M


def contrast(A: np.ndarray, rows: np.ndarray, cols: np.ndarray, k_r: int, k_c: int) -> float:
    """Size-weighted standard deviation of block means: how distinct the blocks are."""
    M = block_means(A, rows, cols, k_r, k_c)
    w = np.outer(np.bincount(rows, minlength=k_r), np.bincount(cols, minlength=k_c)).astype(float)
    mask = ~np.isnan(M)
    mu = np.average(M[mask], weights=w[mask])
    return float(np.sqrt(np.average((M[mask] - mu) ** 2, weights=w[mask])))


def residual(A: np.ndarray) -> np.ndarray:
    """Double-centred matrix: what is left after student ability and skill difficulty are removed."""
    return A - A.mean(axis=1, keepdims=True) - A.mean(axis=0, keepdims=True) + A.mean()


def interaction_contrast(A: np.ndarray, rows: np.ndarray, cols: np.ndarray, k_r: int, k_c: int) -> float:
    """Contrast of the residual matrix: do some student groups struggle with *specific* skill groups?"""
    return contrast(residual(A), rows, cols, k_r, k_c)


def _order_by_accuracy(A: np.ndarray, labels: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Relabel groups so group 0 has the lowest mean accuracy; empty groups go last."""
    means = np.array([
        (A[labels == g].mean() if axis == 0 else A[:, labels == g].mean()) if (labels == g).any() else np.inf
        for g in range(k)
    ])
    remap = np.empty(k, dtype=int)
    remap[np.argsort(means, kind="stable")] = np.arange(k)
    return remap[labels]


def spectral_cocluster(A: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    err = 1.0 - A + 1e-3  # strictly positive error matrix
    model = SpectralCoclustering(n_clusters=k, random_state=seed).fit(err)
    rows = _order_by_accuracy(A, model.row_labels_, k, 0)
    cols = _order_by_accuracy(A, model.column_labels_, k, 1)
    return rows, cols


def spectral_bicluster(A: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Checkerboard biclustering (Kluger et al., 2003); 'log' normalisation removes row/column effects."""
    model = SpectralBiclustering(n_clusters=(k, k), method="log", random_state=seed).fit(A + 1e-3)
    rows = _order_by_accuracy(A, model.row_labels_, k, 0)
    cols = _order_by_accuracy(A, model.column_labels_, k, 1)
    return rows, cols


def kmeans_rows_cols(A: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rows = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(A)
    cols = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(A.T)
    return _order_by_accuracy(A, rows, k, 0), _order_by_accuracy(A, cols, k, 1)


def bootstrap_stability(A: np.ndarray, k: int, method: str = "spectral", n_boot: int = C.N_STABILITY,
                        seed: int = 0) -> dict:
    """Refit on bootstrap samples of students; ARI of skill labels and of (overlapping) student labels."""
    fit = METHODS[method]
    ref_r, ref_c = fit(A, k, seed)
    rng = np.random.default_rng(seed)
    ari_c, ari_r = [], []
    for b in range(n_boot):
        idx = np.unique(rng.choice(len(A), size=len(A), replace=True))
        r, c = fit(A[idx], k, seed + b + 1)
        ari_c.append(adjusted_rand_score(ref_c, c))
        ari_r.append(adjusted_rand_score(ref_r[idx], r))
    return {
        "skill_ari_mean": float(np.mean(ari_c)), "skill_ari_sd": float(np.std(ari_c)),
        "student_ari_mean": float(np.mean(ari_r)), "student_ari_sd": float(np.std(ari_r)),
    }


METHODS = {
    "spectral_cocluster": spectral_cocluster,
    "spectral_bicluster": spectral_bicluster,
    "kmeans_rows_cols": kmeans_rows_cols,
}


def compare_methods(A: np.ndarray, k_range=(3, 4, 5, 6), seed: int = 0, n_boot: int = C.N_STABILITY) -> pd.DataFrame:
    """E5 table: contrast, interaction contrast, empty groups and bootstrap stability per method and k."""
    rows = []
    for method, fit in METHODS.items():
        for k in k_range:
            r, c = fit(A, k, seed)
            rows.append({
                "method": method, "k": k,
                "contrast": contrast(A, r, c, k, k),
                "interaction_contrast": interaction_contrast(A, r, c, k, k),
                "empty_skill_groups": int(k - len(np.unique(c))),
                "min_skill_group": int(np.bincount(c, minlength=k).min()),
                **bootstrap_stability(A, k, method, n_boot, seed),
            })
    return pd.DataFrame(rows)


def choose_method(table: pd.DataFrame, min_ari: float = 0.5) -> tuple[str, int]:
    """Highest interaction contrast among stable fits with no empty or single-skill groups.

    Falls back to K-means on rows and columns (the plan's fallback) when nothing qualifies.
    """
    ok = table[(table.empty_skill_groups == 0) & (table.min_skill_group >= 2) & (table.skill_ari_mean >= min_ari)]
    if ok.empty:
        km = table[table.method == "kmeans_rows_cols"].sort_values("contrast", ascending=False).iloc[0]
        return "kmeans_rows_cols", int(km.k)
    best = ok.sort_values("interaction_contrast", ascending=False).iloc[0]
    return str(best.method), int(best.k)


@dataclass
class CoclusterResult:
    k: int
    skills: list[str]
    skill_groups: np.ndarray
    student_groups: np.ndarray
    block_accuracy: np.ndarray
    skill_answers: pd.Series

    def group_names(self, top: int = 2) -> list[str]:
        names = []
        for g in range(self.k):
            members = [s for s, lab in zip(self.skills, self.skill_groups, strict=True) if lab == g]
            members.sort(key=lambda s: -self.skill_answers.get(s, 0))
            head = ", ".join(members[:top])
            names.append(head + (f" +{len(members) - top} more" if len(members) > top else ""))
        return names

    def weak_skill_groups(self, margin: float = 0.05) -> dict[int, list[int]]:
        """For each student group, skill groups where its accuracy is below the column mean by `margin`."""
        col_mean = np.nanmean(self.block_accuracy, axis=0)
        return {
            i: [j for j in range(self.k) if self.block_accuracy[i, j] < col_mean[j] - margin]
            for i in range(self.k)
        }


def run_cocluster(method: str, k: int, acc: pd.DataFrame, answers: pd.Series, seed: int = 0) -> CoclusterResult:
    A = acc.to_numpy()
    rows, cols = METHODS[method](A, k, seed)
    return CoclusterResult(k, list(acc.columns), cols, rows, block_means(A, rows, cols, k, k), answers)
