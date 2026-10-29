"""推定量の性質をシミュレーションで確認する（卒業論文のシミュレーション部分と同じ問い）

日中 390 ステップの離散経路から高値・安値を取るため、真の連続経路より値幅がわずかに小さく、
どの推定量も数 % 低めに出る。許容幅はそれを織り込んでいる。
"""
import numpy as np
import pytest

from sector_rotation_demo import simulate, volatility as V


def full_sample(estimator, df):
    return float(estimator(df, window=len(df) - 1).iloc[-1])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_constant_vol_all_estimators_recover_sigma(seed):
    df = simulate.ohlc_from_paths(1000, sigma_day=0.01, steps=390, seed=seed)
    for name, est in V.ESTIMATORS.items():
        ratio = full_sample(est, df) / 0.01
        assert 0.90 < ratio < 1.03, (name, ratio)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_drift_biases_range_estimators_but_not_rogers_satchell(seed):
    df = simulate.ohlc_from_paths(1000, sigma_day=0.01, mu_day=0.02, steps=390, seed=seed)
    assert full_sample(V.parkinson, df) / 0.01 > 1.3          # ドリフトを“揺れ”と誤認して過大
    assert full_sample(V.garman_klass, df) / 0.01 > 1.1
    assert 0.85 < full_sample(V.rogers_satchell, df) / 0.01 < 1.03


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_overnight_gap_only_yang_zhang_captures_total_vol(seed):
    total = np.sqrt(0.01 ** 2 + 0.008 ** 2)
    df = simulate.ohlc_from_paths(1000, sigma_day=0.01, overnight_sigma=0.008, steps=390, seed=seed)
    assert 0.92 < full_sample(V.yang_zhang, df) / total < 1.03
    for est in (V.parkinson, V.garman_klass, V.rogers_satchell):
        assert full_sample(est, df) / total < 0.85             # 夜間の分を取りこぼす
