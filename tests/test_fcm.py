import numpy as np
import pytest

from aip.fcm import FuzzyCMeans, fcm, memberships, partition_coefficient, xie_beni


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [5, 5], [0, 6]], float)
    return np.vstack([c + rng.normal(0, 0.6, (60, 2)) for c in centers]), centers


def test_memberships_sum_to_one_and_are_positive():
    X, centers = blobs()
    U = memberships(X, centers, 2.0)
    assert np.allclose(U.sum(axis=1), 1)
    assert (U > 0).all()


def test_point_on_a_centre_belongs_to_it():
    centers = np.array([[0.0, 0.0], [3.0, 0.0]])
    U = memberships(np.array([[0.0, 0.0]]), centers, 2.0)
    assert U[0, 0] > 0.999


def test_recovers_blob_centres():
    X, true = blobs()
    model = FuzzyCMeans(n_clusters=3, m=2.0, random_state=0).fit(X)
    found = model.cluster_centers_
    for t in true:
        assert np.min(np.linalg.norm(found - t, axis=1)) < 0.5


def test_matches_scikit_fuzzy_from_the_same_start():
    skfuzzy = pytest.importorskip("skfuzzy")
    X, _ = blobs(1)
    rng = np.random.default_rng(3)
    U0 = rng.random((len(X), 3))
    U0 /= U0.sum(axis=1, keepdims=True)
    ours, U, _ = fcm(X, 3, m=2.0, max_iter=500, tol=1e-9, init_U=U0)
    cntr, u_sk, *_ = skfuzzy.cluster.cmeans(X.T, 3, 2.0, error=1e-9, maxiter=500, init=U0.T, seed=0)
    assert np.allclose(np.sort(ours, axis=0), np.sort(cntr, axis=0), atol=1e-4)


def test_lower_m_gives_crisper_partition():
    X, _ = blobs()
    pcs = [partition_coefficient(FuzzyCMeans(3, m=m).fit(X).u_) for m in (1.3, 2.0, 3.0)]
    assert pcs[0] > pcs[1] > pcs[2]


def test_xie_beni_prefers_true_number_of_clusters():
    X, _ = blobs()
    xb = {c: xie_beni(X, (f := FuzzyCMeans(c).fit(X)).u_, f.cluster_centers_) for c in (2, 3, 5)}
    assert xb[3] < xb[5]


def test_predict_proba_on_training_data_matches_fit():
    X, _ = blobs()
    model = FuzzyCMeans(3).fit(X)
    assert np.allclose(model.predict_proba(X), model.u_, atol=1e-4)
