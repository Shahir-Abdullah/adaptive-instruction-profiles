import numpy as np

from aip.cocluster import contrast, kmeans_rows_cols, residual
from aip.evaluate import classification_metrics, fast_auc, paired_bootstrap
from aip.profiles import PROFILE_NAMES, knee_point, name_profiles

FEATS = ["mean_score", "n_submitted", "n_failed", "mean_days_late", "total_clicks", "active_days",
         "days_since_last", "click_slope", "click_half_change"]


def test_names_are_distinct_and_sensible():
    hi_all = np.array([1.5, 1, -1, -0.5, 1.5, 1.5, -1, 0.2, 0.2])
    lo_all = -hi_all
    late = np.array([0, 0, 0, 2.5, 0, 0, 0, 0, 0])
    names = name_profiles(np.vstack([hi_all, lo_all, late]), FEATS)
    assert len(set(names)) == 3 and set(names) <= set(PROFILE_NAMES)
    assert names[0] == "Engaged achievers"
    assert names[2] == "Steady but late"


def test_knee_point_finds_elbow():
    y = np.concatenate([np.linspace(0, 1, 90), np.linspace(1.1, 10, 10)])
    assert 0.9 <= knee_point(y) <= 2


def test_fast_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500) + 0.3 * y
    assert np.isclose(fast_auc(y, p), roc_auc_score(y, p))


def test_metrics_and_paired_bootstrap():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.6, 0.4, 0.1])
    m = classification_metrics(y, p, 0.5)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1
    d = paired_bootstrap(y, p, 0.5, p, 0.5, n=50)
    assert d["d_f1"] == 0 and d["d_auc"] == 0


def test_residual_removes_main_effects_and_contrast():
    rng = np.random.default_rng(0)
    A = rng.random((40, 12))
    R = residual(A)
    assert np.allclose(R.mean(axis=0), 0) and np.allclose(R.mean(axis=1), 0)
    r, c = kmeans_rows_cols(A, 3)
    assert contrast(A, r, c, 3, 3) >= 0
