"""OHLC からのボラティリティ推定量

すべて「日次」の標準偏差を返す（年率にするには annualize() を使う）。
入力は列 open, high, low, close を持つ DataFrame（日付順）。

  Parkinson       : 日中のレンジ（高値÷安値）だけを使う。ドリフト 0・夜間ギャップなしが前提
  Garman–Klass    : レンジ + 始値→終値。前提は Parkinson と同じ
  Rogers–Satchell : 始値基準の高値・安値・終値。ドリフトがあっても偏らないが、夜間は扱えない
  Yang–Zhang      : 夜間・日中・RS の 3 つを重み付きで合成。ドリフトも夜間ギャップも扱える
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def parkinson(df: pd.DataFrame, window: int = 20) -> pd.Series:
    hl = np.log(df["high"] / df["low"])
    return np.sqrt((hl ** 2).rolling(window).mean() / (4 * np.log(2)))   # E[(ln H/L)^2] = 4 ln2 · σ²


def garman_klass(df: pd.DataFrame, window: int = 20) -> pd.Series:
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return np.sqrt((0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2).rolling(window).mean())


def _rs_terms(df: pd.DataFrame) -> pd.Series:
    h = np.log(df["high"] / df["open"])
    l = np.log(df["low"] / df["open"])
    c = np.log(df["close"] / df["open"])
    return h * (h - c) + l * (l - c)          # = ln(H/O)ln(H/C) + ln(L/O)ln(L/C)：ドリフト項が期待値で消える


def rogers_satchell(df: pd.DataFrame, window: int = 20) -> pd.Series:
    return np.sqrt(_rs_terms(df).rolling(window).mean())


def yang_zhang(df: pd.DataFrame, window: int = 20) -> pd.Series:
    overnight = np.log(df["open"] / df["close"].shift(1))   # 前日終値 → 当日始値
    intraday = np.log(df["close"] / df["open"])             # 始値 → 終値
    k = 0.34 / (1.34 + (window + 1) / (window - 1))         # 推定量の分散を最小にする重み（Yang & Zhang, 2000）
    var = (overnight.rolling(window).var()
           + k * intraday.rolling(window).var()
           + (1 - k) * _rs_terms(df).rolling(window).mean())
    return np.sqrt(var)


def annualize(daily_sigma: pd.Series, periods: int = TRADING_DAYS) -> pd.Series:
    return daily_sigma * np.sqrt(periods)


ESTIMATORS = {
    "Parkinson": parkinson,
    "Garman–Klass": garman_klass,
    "Rogers–Satchell": rogers_satchell,
    "Yang–Zhang": yang_zhang,
}
