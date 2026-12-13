"""Metrics, bootstrap confidence intervals, paired comparisons and the fairness check."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney rank formula (fast enough for 1000 bootstrap resamples)."""
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def classification_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "f1": f1, "recall": rec, "precision": prec, "auc": fast_auc(y, p),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "accuracy": (tp + tn) / len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximises F1 on validation data."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [classification_metrics(y, p, t)["f1"] for t in grid]
    return float(grid[int(np.argmax(f1s))])


def _f1_auc(y, p, thr):
    yhat = p >= thr
    tp = np.sum(yhat & (y == 1))
    denom = yhat.sum() + (y == 1).sum()
    return (2 * tp / denom if denom else 0.0), fast_auc(y, p)


def bootstrap_ci(y: np.ndarray, p: np.ndarray, thr: float, n: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """95% percentile bootstrap CI for test-set F1 and AUC."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    stats = np.array([_f1_auc(y[i], p[i], thr) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {"f1_lo": lo[0], "f1_hi": hi[0], "auc_lo": lo[1], "auc_hi": hi[1]}


def paired_bootstrap(y: np.ndarray, p_a: np.ndarray, thr_a: float, p_b: np.ndarray, thr_b: float,
                     n: int = 1000, seed: int = 0) -> dict:
    """Difference B - A in F1 and AUC on the same resamples, with a 95% CI and one-sided p-value."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        fa, aa = _f1_auc(y[i], p_a[i], thr_a)
        fb, ab = _f1_auc(y[i], p_b[i], thr_b)
        d.append((fb - fa, ab - aa))
    d = np.array(d)
    fa, aa = _f1_auc(y, p_a, thr_a)
    fb, ab = _f1_auc(y, p_b, thr_b)
    return {
        "d_f1": fb - fa, "d_f1_lo": np.percentile(d[:, 0], 2.5), "d_f1_hi": np.percentile(d[:, 0], 97.5),
        "p_f1": float((d[:, 0] <= 0).mean()),
        "d_auc": ab - aa, "d_auc_lo": np.percentile(d[:, 1], 2.5), "d_auc_hi": np.percentile(d[:, 1], 97.5),
        "p_auc": float((d[:, 1] <= 0).mean()),
    }


def fairness_table(y: np.ndarray, p: np.ndarray, thr: float, groups: pd.DataFrame) -> pd.DataFrame:
    """E6: recall and false-positive rate by each protected attribute."""
    rows = []
    for attr in groups.columns:
        for g, idx in groups.groupby(attr).groups.items():
            ii = groups.index.get_indexer(idx)
            m = classification_metrics(y[ii], p[ii], thr)
            rows.append({
                "attribute": attr, "group": str(g), "n": len(ii), "base_rate": float(y[ii].mean()),
                "recall": m["recall"], "fpr": m["fpr"], "f1": m["f1"], "auc": m["auc"],
            })
    return pd.DataFrame(rows)


def mean_sd(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    g = df.groupby(by)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    return out.reset_index()
