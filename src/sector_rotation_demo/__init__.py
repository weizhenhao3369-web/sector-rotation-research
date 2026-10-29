"""セクターローテーション研究の公開用ミニ実装

- volatility : OHLC からのボラティリティ推定量（Parkinson / Garman–Klass / Rogers–Satchell / Yang–Zhang）
- position   : ポジション層（MA200 フィルター・ボラティリティ目標・下落局面での半減）とバックテスト
- evaluate   : 成績指標と「2 期間・Newey–West・z ≥ 3」の判定
- simulate   : 検証用の疑似 OHLC データ（実データは再配布できないため）
"""
from . import evaluate, position, simulate, volatility

__all__ = ["evaluate", "position", "simulate", "volatility"]
