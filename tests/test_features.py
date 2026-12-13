import numpy as np
import pandas as pd

from aip.features import Preprocessor, _slope


def test_slope_of_a_line():
    y = np.array([[1, 3, 5, 7], [4, 4, 4, 4]], float)
    assert np.allclose(_slope(y), [2, 0])


def test_slope_with_one_point_is_zero():
    assert np.allclose(_slope(np.array([[5.0]])), [0])


def frame():
    return pd.DataFrame({"clicks": [0, 9, 99, np.nan], "score": [50, 60, np.nan, 80]})


def test_preprocessor_log_impute_scale():
    pp = Preprocessor(["clicks", "score"], ["clicks"]).fit(frame())
    Z = pp.transform(frame())
    assert not np.isnan(Z).any()
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1)
    # the imputed value equals the training median (on the log scale for clicks)
    assert np.isclose(pp.median_[0], np.median(np.log1p([0, 9, 99])))


def test_preprocessor_uses_training_statistics_only():
    train = frame()
    test = pd.DataFrame({"clicks": [1000.0], "score": [100.0]})
    pp = Preprocessor(["clicks", "score"], ["clicks"]).fit(train)
    z = pp.transform(test)
    assert z[0, 1] == (100 - pp.mean_[1]) / pp.scale_[1]


def test_inverse_transform_round_trip():
    df = pd.DataFrame({"clicks": [1.0, 10, 100], "score": [40.0, 60, 80]})
    pp = Preprocessor(["clicks", "score"], ["clicks"]).fit(df)
    back = pp.inverse_transform(pp.transform(df))
    assert np.allclose(back, df.to_numpy())


def test_constant_column_does_not_divide_by_zero():
    df = pd.DataFrame({"a": [1.0, 1, 1]})
    assert np.allclose(Preprocessor(["a"]).fit(df).transform(df), 0)
