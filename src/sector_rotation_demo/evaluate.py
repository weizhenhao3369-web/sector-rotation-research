"""成績指標と「2 期間判定」

研究で全ての仮説に使った合格基準：
  サンプルを前半 A・後半 B に分け、それぞれで Newey–West の t 値を出す。
  Stouffer の z = (t_A + t_B) / √2 が 3 以上、かつ t_A と t_B が同じ符号のときだけ「通過」。
片方の期間だけの偶然（A 株は 2016 年前後で順張り → 逆張りに構造が変わった）を通さないための基準。
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(returns: pd.Series) -> float:
    nav = (1 + returns).cumprod()
    return float((nav / nav.cummax() - 1).min())


def perf(returns: pd.Series, periods: int = TRADING_DAYS) -> dict:
    nav_end = float((1 + returns).prod())
    years = len(returns) / periods
    vol = float(returns.std(ddof=1) * np.sqrt(periods))
    return {
        "CAGR": nav_end ** (1 / years) - 1,
        "Vol": vol,
        "Sharpe": float(returns.mean() * periods / vol) if vol > 0 else np.nan,   # 無リスク金利 0 として
        "MaxDD": max_drawdown(returns),
    }


def newey_west_t(x, lags: int) -> float:
    """平均が 0 かどうかの t 値。自己相関を Bartlett カーネルで補正する（重なりのある収益に必要）。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    e = x - x.mean()
    var = e @ e / n
    for j in range(1, lags + 1):
        var += 2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / n
    return float(x.mean() / np.sqrt(var / n))


def two_period_test(x: pd.Series, split, lags: int = 10, z_min: float = 3.0) -> dict:
    a = x[x.index < split]
    b = x[x.index >= split]
    ta, tb = newey_west_t(a, lags), newey_west_t(b, lags)
    z = (ta + tb) / np.sqrt(2)
    return {"t_A": ta, "t_B": tb, "z": float(z),
            "passed": bool(z >= z_min and np.sign(ta) == np.sign(tb))}
