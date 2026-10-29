"""検証用の疑似データ

元の研究データ（有料 API）は再配布できないため、手法の動作確認はシミュレーションで行う。
ここで作ったデータで良い成績が出ても、実市場で有効という証拠にはならない。
"""
import numpy as np
import pandas as pd


def ohlc_from_paths(n_days: int, sigma_day, mu_day=0.0, overnight_sigma: float = 0.0,
                    steps: int = 78, seed: int = 0, start: str = "2015-01-05",
                    s0: float = 100.0) -> pd.DataFrame:
    """日中を steps 分割した幾何ブラウン運動の経路から、各日の OHLC を作る。

    sigma_day, mu_day : 日中部分の日次ボラティリティ・ドリフト（スカラーか長さ n_days の配列）
    overnight_sigma   : 前日終値 → 当日始値のギャップの標準偏差
    """
    rng = np.random.default_rng(seed)
    sigma = np.broadcast_to(np.asarray(sigma_day, dtype=float), (n_days,))
    mu = np.broadcast_to(np.asarray(mu_day, dtype=float), (n_days,))
    dt = 1.0 / steps

    z = rng.standard_normal((n_days, steps))
    incr = (mu[:, None] - 0.5 * sigma[:, None] ** 2) * dt + sigma[:, None] * np.sqrt(dt) * z
    gap = overnight_sigma * rng.standard_normal(n_days) - 0.5 * overnight_sigma ** 2

    intraday = incr.sum(axis=1)
    log_close = np.log(s0) + np.cumsum(gap + intraday)
    log_open = log_close - intraday
    path = log_open[:, None] + np.cumsum(incr, axis=1)       # 各ステップ後の対数価格
    log_high = np.maximum(log_open, path.max(axis=1))
    log_low = np.minimum(log_open, path.min(axis=1))

    index = pd.bdate_range(start, periods=n_days, name="date")
    return pd.DataFrame({"open": np.exp(log_open), "high": np.exp(log_high),
                         "low": np.exp(log_low), "close": np.exp(log_close)}, index=index)


def regime_market(n_days: int = 2520, seed: int = 7, steps: int = 78,
                  mean_calm: float = 250, mean_stress: float = 60,
                  mu=(0.0007, -0.0010), sig=(0.011, 0.022)) -> pd.DataFrame:
    """平穏（緩やかな上昇）と荒れ（下落・高ボラ）の 2 状態を行き来する指数。

    列 regime：0 = 平穏、1 = 荒れ。各状態の平均継続日数は mean_calm / mean_stress。
    mu, sig：各状態の日次ドリフトと日次ボラ（年率およそ +18% / −25%、17% / 35%）。
    既定値は「長期で年率リターン約 7%・ボラ約 22%」という一般的な株価指数に近づけたもので、
    戦略の成績を見て決めたものではない。
    """
    rng = np.random.default_rng(seed)
    p_stay = (1 - 1 / mean_calm, 1 - 1 / mean_stress)
    state = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        s = state[t - 1]
        state[t] = s if rng.random() < p_stay[s] else 1 - s
    df = ohlc_from_paths(n_days, sigma_day=np.where(state == 0, sig[0], sig[1]),
                         mu_day=np.where(state == 0, mu[0], mu[1]),
                         overnight_sigma=0.004, steps=steps, seed=seed + 1)
    df["regime"] = state
    return df
