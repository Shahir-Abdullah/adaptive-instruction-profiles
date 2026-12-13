"""Layer 1: student profiles.

Fuzzy C-means (main), K-means (hard baseline), Ward dendrogram (second opinion
on the number of profiles), DBSCAN / HDBSCAN (students who fit no profile) and a
10x10 SOM (class map for the website).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from minisom import MiniSom
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from .fcm import FuzzyCMeans, partition_coefficient, xie_beni

# ---------------------------------------------------------------------------
# Hard / soft clustering
# ---------------------------------------------------------------------------

def fit_kmeans(Z: np.ndarray, k: int, seed: int = 0) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(Z)


def fit_fcm(Z: np.ndarray, c: int, seed: int = 0, m: float = 1.5) -> FuzzyCMeans:
    return FuzzyCMeans(n_clusters=c, m=m, n_init=3, random_state=seed).fit(Z)


def _sample(n: int, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(size, n), replace=False)


def selection_table(Z: np.ndarray, c_range, seed: int = 0, sample: int = 5000, m: float = 1.5) -> pd.DataFrame:
    """E1: validity indices for FCM and K-means across numbers of profiles."""
    idx = _sample(len(Z), sample, seed)
    rows = []
    for c in c_range:
        f = fit_fcm(Z, c, seed, m=m)
        km = fit_kmeans(Z, c, seed)
        f_lab = f.u_.argmax(axis=1)
        rows.append({
            "c": c,
            "m": m,
            "fcm_pc": partition_coefficient(f.u_),
            "fcm_xb": xie_beni(Z, f.u_, f.cluster_centers_, f.m),
            "fcm_silhouette": silhouette_score(Z[idx], f_lab[idx]) if len(set(f_lab[idx])) > 1 else np.nan,
            "fcm_db": davies_bouldin_score(Z, f_lab) if len(set(f_lab)) > 1 else np.nan,
            "km_silhouette": silhouette_score(Z[idx], km.labels_[idx]),
            "km_db": davies_bouldin_score(Z, km.labels_),
            "km_inertia": km.inertia_,
        })
    return pd.DataFrame(rows)


def choose_c(table: pd.DataFrame, lo: int = 3, hi: int = 6) -> int:
    """Average rank over silhouette (high), Davies-Bouldin (low), PC (high), Xie-Beni (low).

    Restricted to the 3-6 range of H1 so the profiles stay interpretable.
    """
    t = table[(table.c >= lo) & (table.c <= hi)].copy()
    ranks = pd.concat([
        t["fcm_silhouette"].rank(ascending=False),
        t["fcm_db"].rank(ascending=True),
        t["fcm_pc"].rank(ascending=False),
        t["fcm_xb"].rank(ascending=True),
        t["km_silhouette"].rank(ascending=False),
    ], axis=1).mean(axis=1)
    return int(t.loc[ranks.idxmin(), "c"])


# ---------------------------------------------------------------------------
# Naming profiles
# ---------------------------------------------------------------------------

PROFILE_NAMES = [
    "Engaged achievers",
    "Steady but late",
    "Low-engagement strugglers",
    "Early drop-off risk",
    "Quiet achievers",
    "Active but struggling",
    "Middle of the pack",
]

# Which features push each behavioural index up (+1) or down (-1).
INDEX_DEFS = {
    "perf": {"mean_score": 1, "n_failed": -1, "n_submitted": 0.5, "G1": 1, "failures": -1},
    "eng": {"total_clicks": 1, "active_days": 1, "days_since_last": -1, "studytime": 1},
    "late": {"mean_days_late": 1, "absences": 0.5},
    "drop": {"click_slope": -1, "click_half_change": -1},
}


def behaviour_indices(centers: np.ndarray, features: list[str]) -> pd.DataFrame:
    out = {}
    for name, weights in INDEX_DEFS.items():
        cols = [(features.index(f), w) for f, w in weights.items() if f in features]
        if not cols:
            out[name] = np.zeros(len(centers))
            continue
        out[name] = sum(w * centers[:, j] for j, w in cols) / sum(abs(w) for _, w in cols)
    return pd.DataFrame(out)


def name_profiles(centers: np.ndarray, features: list[str]) -> list[str]:
    """Give each centroid a plain name by matching behaviour indices to name templates.

    The Hungarian algorithm assigns distinct names so that the total fit is best.
    """
    b = behaviour_indices(centers, features)
    p, e, late, d = b["perf"], b["eng"], b["late"], b["drop"]
    # A template only fits when *all* its conditions hold, hence the minimum.
    score = np.column_stack([
        np.minimum(p, e),                        # Engaged achievers
        late - 0.5 * e.abs(),                    # Steady but late
        -e - 0.5 * p,                            # Low-engagement strugglers
        d - 0.3 * p,                             # Early drop-off risk
        np.minimum(p, -e),                       # Quiet achievers
        np.minimum(e, -p),                       # Active but struggling
        0.25 - np.max(np.abs(b[["perf", "eng", "late", "drop"]].to_numpy()), axis=1),  # Middle of the pack
    ])
    rows, cols = linear_sum_assignment(-score)
    names = [""] * len(centers)
    for r, c in zip(rows, cols, strict=True):
        names[r] = PROFILE_NAMES[c]
    return names


# ---------------------------------------------------------------------------
# Outliers: DBSCAN (predictable for new students) and HDBSCAN (second opinion)
# ---------------------------------------------------------------------------

def knee_point(values: np.ndarray) -> float:
    """Kneedle-style knee of a sorted curve: the point furthest from the chord."""
    y = np.sort(values)
    x = np.linspace(0, 1, len(y))
    yn = (y - y[0]) / (y[-1] - y[0] + 1e-12)
    return float(y[np.argmax(x - yn)])


@dataclass
class DBSCANOutliers:
    eps: float
    min_pts: int
    core: np.ndarray
    noise_share: float

    def is_outlier(self, Z: np.ndarray) -> np.ndarray:
        """A new student is an outlier if no training core point lies within eps."""
        nn = NearestNeighbors(n_neighbors=1).fit(self.core)
        d, _ = nn.kneighbors(Z)
        return d[:, 0] > self.eps


def fit_dbscan(Z: np.ndarray, seed: int = 0, sample: int = 8000) -> DBSCANOutliers:
    idx = _sample(len(Z), sample, seed)
    Zs = Z[idx]
    min_pts = 2 * Z.shape[1]
    kd, _ = NearestNeighbors(n_neighbors=min_pts).fit(Zs).kneighbors(Zs)
    eps = knee_point(kd[:, -1])
    db = DBSCAN(eps=eps, min_samples=min_pts).fit(Zs)
    core = Zs[db.core_sample_indices_]
    return DBSCANOutliers(eps=eps, min_pts=min_pts, core=core, noise_share=float((db.labels_ == -1).mean()))


def hdbscan_summary(Z: np.ndarray, seed: int = 0, sample: int = 5000) -> dict:
    idx = _sample(len(Z), sample, seed)
    lab = HDBSCAN(min_cluster_size=50).fit(Z[idx]).labels_
    return {"n_clusters": int(lab.max() + 1), "noise_share": float((lab == -1).mean())}


# ---------------------------------------------------------------------------
# Ward dendrogram and SOM
# ---------------------------------------------------------------------------

def ward_linkage(Z: np.ndarray, seed: int = 0, sample: int = 5000) -> np.ndarray:
    return linkage(Z[_sample(len(Z), sample, seed)], method="ward")


def dendrogram_gap_k(L: np.ndarray, k_range=(3, 4, 5, 6, 7, 8)) -> int:
    """Number of clusters just below the largest jump in merge height."""
    h = L[:, 2][::-1]  # h[0] = last merge (2 -> 1 clusters)
    gaps = {k: h[k - 2] - h[k - 1] for k in k_range}
    return max(gaps, key=gaps.get)


def fit_som(Z: np.ndarray, size: int = 10, seed: int = 0, iters: int = 20000) -> MiniSom:
    som = MiniSom(size, size, Z.shape[1], sigma=1.5, learning_rate=0.5, random_seed=seed)
    # Deterministic PCA initialisation (MiniSom's own pca_weights_init hangs in this environment):
    # spread the grid over the plane of the first two principal components.
    vals, vecs = np.linalg.eigh(np.cov(Z.T))
    pc = vecs[:, ::-1][:, :2] * np.sqrt(vals[::-1][:2])
    lin = np.linspace(-1, 1, size)
    som._weights = Z.mean(axis=0) + lin[:, None, None] * pc[:, 0] + lin[None, :, None] * pc[:, 1]
    som.train_random(Z, iters)
    return som


def som_cells(som: MiniSom, Z: np.ndarray) -> np.ndarray:
    """(row, col) of the best-matching unit for each student."""
    return np.array([som.winner(z) for z in Z])
