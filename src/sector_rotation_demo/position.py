"""ポジション層とバックテスト

研究で唯一 2 期間とも有効だった「どれだけ持つか」の部分を、最小限の形で実装したもの。
シグナルは t 日の終値までの情報だけで計算し、t+1 日の始値で売買する（前視なし）。

  1. MA200 フィルター   : 終値 ≥ 200 日移動平均なら 100%、下なら 50%
  2. ボラティリティ目標 : 比率 × min(1, 目標ボラ ÷ 直近の Yang–Zhang ボラ)
  3. 下落局面での半減   : 終値 < MA60 < MA120 かつ MA60 が 20 日前より下 → さらに ×0.5

※ 元の研究では 3 は月末判定・業種バスケット対象など細部が異なる。ここでは日次の単一指数で簡略化している。
"""
import numpy as np
import pandas as pd

from .volatility import annualize, yang_zhang


def ma_filter(close: pd.Series, window: int = 200, low: float = 0.5) -> pd.Series:
    ma = close.rolling(window).mean()
    pos = pd.Series(np.where(close >= ma, 1.0, low), index=close.index)
    return pos.where(ma.notna())                    # 移動平均が計算できない期間は NaN（取引しない）


def vol_target(pos: pd.Series, vol_annual: pd.Series, target: float = 0.20, cap: float = 1.0) -> pd.Series:
    return pos * (target / vol_annual).clip(upper=cap)


def down_state(close: pd.Series) -> pd.Series:
    ma60 = close.rolling(60).mean()
    ma120 = close.rolling(120).mean()
    slope = ma60 / ma60.shift(20) - 1
    return (close < ma60) & (ma60 < ma120) & (slope < 0)


def layered_positions(df: pd.DataFrame, target: float = 0.20) -> dict:
    """比較用の 3 本：持ちっぱなし / MA200 のみ / 3 層すべて"""
    close = df["close"]
    base = ma_filter(close)
    vol = annualize(yang_zhang(df, 20))
    layered = vol_target(base, vol, target)
    layered = layered.where(~down_state(close), layered * 0.5)
    hold = pd.Series(1.0, index=close.index).where(base.notna())   # 比較期間をそろえる
    return {"Buy & hold": hold, "MA200 half": base, "Layered": layered}


def backtest(df: pd.DataFrame, signal: pd.Series, cost: float = 0.0006) -> pd.Series:
    """日次リターンを返す。

    signal[t] は t 日終値で決めた保有比率。売買は t+1 日の始値。
      ・t+1 日の夜間（t 日終値 → t+1 日始値）は、まだ古い比率 signal[t-1] で持っている
      ・t+1 日の日中（始値 → 終値）は、新しい比率 signal[t] で持つ
    cost は片道コスト（ETF 想定：手数料 0.01% + スリッページ 0.05%）。
    """
    night = df["open"] / df["close"].shift(1) - 1
    day = df["close"] / df["open"] - 1
    w_night = signal.shift(2)
    w_day = signal.shift(1)
    turnover = (w_day - w_night).abs()
    ret = (1 + w_night * night) * (1 + w_day * day) - 1 - cost * turnover
    return ret.dropna()
