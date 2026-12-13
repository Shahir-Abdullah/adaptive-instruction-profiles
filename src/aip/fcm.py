"""Fuzzy C-means, written from scratch in NumPy.

The same maths is repeated in ``site/src/lib/fcm.ts`` so the browser demo gives
identical memberships; ``scripts/export_for_web.py`` writes shared test vectors.

Objective:  J_m = sum_i sum_j u_ij^m ||x_i - v_j||^2,  sum_j u_ij = 1
Centres:    v_j  = sum_i u_ij^m x_i / sum_i u_ij^m
Membership: u_ij = 1 / sum_k (d_ij / d_ik)^(2/(m-1))
"""

from __future__ import annotations

import numpy as np

EPS = 1e-10


def memberships(X: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    """Membership of each row of X in each centre (rows sum to 1)."""
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    d2 = np.fmax(d2, EPS)
    # (d_ij/d_ik)^(2/(m-1)) == (d2_ij/d2_ik)^(1/(m-1))
    inv = d2 ** (-1.0 / (m - 1.0))
    return inv / inv.sum(axis=1, keepdims=True)


def update_centers(X: np.ndarray, U: np.ndarray, m: float) -> np.ndarray:
    um = U**m
    return (um.T @ X) / um.sum(axis=0)[:, None]


def objective(X: np.ndarray, U: np.ndarray, centers: np.ndarray, m: float) -> float:
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return float(((U**m) * d2).sum())


def fcm(
    X: np.ndarray,
    c: int,
    m: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-6,
    seed: int = 0,
    init_U: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run FCM from one start. Returns (centers, U, n_iter)."""
    rng = np.random.default_rng(seed)
    if init_U is None:
        U = rng.random((len(X), c))
        U /= U.sum(axis=1, keepdims=True)
    else:
        U = init_U / init_U.sum(axis=1, keepdims=True)
    for it in range(1, max_iter + 1):
        centers = update_centers(X, U, m)
        U_new = memberships(X, centers, m)
        if np.abs(U_new - U).max() < tol:
            return centers, U_new, it
        U = U_new
    return update_centers(X, U, m), U, max_iter


class FuzzyCMeans:
    """Scikit-learn style wrapper with several random starts; keeps the lowest objective."""

    def __init__(self, n_clusters: int = 4, m: float = 2.0, n_init: int = 3, max_iter: int = 300,
                 tol: float = 1e-6, random_state: int = 0):
        self.n_clusters = n_clusters
        self.m = m
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: np.ndarray, y=None):
        best = None
        for k in range(self.n_init):
            centers, U, n_iter = fcm(X, self.n_clusters, self.m, self.max_iter, self.tol,
                                     seed=self.random_state * 1000 + k)
            J = objective(X, U, centers, self.m)
            if best is None or J < best[0]:
                best = (J, centers, U, n_iter)
        self.objective_, centers, U, self.n_iter_ = best
        # Canonical order (by first coordinate) so repeated runs are comparable.
        order = np.lexsort(centers.T[::-1])
        self.cluster_centers_ = centers[order]
        self.u_ = U[:, order]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return memberships(X, self.cluster_centers_, self.m)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ---------------------------------------------------------------------------
# Validity indices (E1)
# ---------------------------------------------------------------------------

def partition_coefficient(U: np.ndarray) -> float:
    """PC = (1/n) sum u_ij^2, in [1/c, 1]; higher = crisper partition."""
    return float((U**2).sum() / len(U))


def xie_beni(X: np.ndarray, U: np.ndarray, centers: np.ndarray, m: float = 2.0) -> float:
    """XB = J_m / (n * min_{j!=k} ||v_j - v_k||^2); lower = compact and well separated."""
    cd = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(cd, np.inf)
    return objective(X, U, centers, m) / (len(X) * cd.min())
