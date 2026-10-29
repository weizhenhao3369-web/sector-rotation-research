import numpy as np
import pandas as pd
import pytest

from sector_rotation_demo import evaluate as E


def test_newey_west_with_zero_lag_is_plain_t():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300) * 0.01 + 0.002
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert np.isclose(E.newey_west_t(x, 0), plain)


def test_newey_west_matches_statsmodels_hac():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(1)
    x = pd.Series(rng.standard_normal(500) * 0.01 + 0.001).rolling(3).mean().dropna().to_numpy()
    for lags in (1, 5, 10):
        res = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
        assert np.isclose(E.newey_west_t(x, lags), float(res.tvalues[0]))


def test_two_period_requires_same_sign():
    idx = pd.bdate_range("2010-01-01", periods=400)
    rng = np.random.default_rng(2)
    x = pd.Series(rng.standard_normal(400) * 0.01, index=idx)
    x.iloc[:200] += 0.01            # 前半だけ強くプラス
    x.iloc[200:] -= 0.002           # 後半はマイナス
    res = E.two_period_test(x, idx[200], lags=5)
    assert np.isclose(res["z"], (res["t_A"] + res["t_B"]) / np.sqrt(2))
    assert res["t_A"] > 0 > res["t_B"] and not res["passed"]
