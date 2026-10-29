"""前視（未来の情報の混入）がないことを確認する

1. t 日のシグナルは、t 日までのデータだけで計算しても同じ値になる
2. t 日のシグナルを書き換えても、t 日以前のリターンは変わらない（売買は t+1 日の始値）
"""
import numpy as np

from sector_rotation_demo import position, simulate


def test_signal_at_t_uses_only_data_up_to_t():
    df = simulate.regime_market(n_days=700, seed=3)
    full = position.layered_positions(df)
    for t in (250, 400, 699):
        part = position.layered_positions(df.iloc[: t + 1])
        for name in full:
            assert np.isclose(full[name].iloc[t], part[name].iloc[t], equal_nan=True), (name, t)


def test_changing_signal_at_t_does_not_change_past_returns():
    df = simulate.regime_market(n_days=600, seed=4)
    sig = position.layered_positions(df)["Layered"]
    base = position.backtest(df, sig)
    t = 400
    flipped = sig.copy()
    flipped.iloc[t] = 0.0 if flipped.iloc[t] > 0 else 1.0
    alt = position.backtest(df, flipped)
    day_t = sig.index[t]
    assert np.allclose(base[base.index <= day_t], alt[alt.index <= day_t])
    assert not np.allclose(base[base.index > day_t], alt[alt.index > day_t])   # 翌日以降には効く
