"""シミュレーションでの動作確認

    python examples/demo.py          # 約 20 秒

1. 4 つのボラティリティ推定量が、3 つの状況（一定ボラ / 強いドリフト / 夜間ギャップ）でどれだけずれるか
2. ポジション層（MA200 → +ボラ目標 → +下落局面の半減）を、同じ設定の市場 200 本で持ちっぱなしと比べる
3. 研究と同じ合格基準（2 期間・Newey–West・z ≥ 3）を「平均リターンの差」に当てるとどうなるか

注意：ここでの数字は「手法が想定どおり動くか」の確認であり、実市場で有効という証拠ではない。
1 本の経路だけで判断すると運に左右されるので、200 本の分布で見る。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sector_rotation_demo import evaluate, position, simulate, volatility  # noqa: E402

N_SIMS = 200
COLORS = {"Layered": "#2a78d6", "MA200 half": "#eb6834", "Buy & hold": "#8f8e8a"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"


def estimator_table() -> pd.DataFrame:
    cases = {
        "一定ボラ": dict(sigma_day=0.01),
        "強いドリフト": dict(sigma_day=0.01, mu_day=0.02),
        "夜間ギャップ": dict(sigma_day=0.01, overnight_sigma=0.008),
    }
    rows = {}
    for label, kw in cases.items():
        true = np.sqrt(kw["sigma_day"] ** 2 + kw.get("overnight_sigma", 0.0) ** 2)
        df = simulate.ohlc_from_paths(1000, steps=390, seed=0, **kw)
        rows[label] = {name: float(est(df, window=len(df) - 1).iloc[-1]) / true
                       for name, est in volatility.ESTIMATORS.items()}
    return pd.DataFrame(rows).T.round(2)


def run_one(seed: int):
    df = simulate.regime_market(n_days=2520, seed=seed)
    signals = position.layered_positions(df)
    rets = pd.DataFrame({name: position.backtest(df, s) for name, s in signals.items()}).dropna()
    perf = {name: evaluate.perf(rets[name]) for name in rets}
    excess = rets["Layered"] - rets["Buy & hold"]
    test = evaluate.two_period_test(excess, rets.index[len(rets) // 2], lags=10)
    return df, rets, perf, test


def simulate_many():
    rows = []
    for seed in range(N_SIMS):
        _, _, perf, test = run_one(seed)
        row = {"seed": seed, "passed": test["passed"], "z": test["z"]}
        for name, p in perf.items():
            for k, v in p.items():
                row[f"{name}|{k}"] = v
        rows.append(row)
        if (seed + 1) % 50 == 0:
            print(f"   … {seed + 1}/{N_SIMS}")
    return pd.DataFrame(rows)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b8b2")
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_path(df, rets, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, PercentFormatter

    nav = (1 + rets).cumprod()
    dd = nav / nav.cummax() - 1
    stress = df["regime"].reindex(nav.index).fillna(0).astype(bool)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]}, facecolor=SURFACE)
    for ax in (ax1, ax2):
        style(ax)
        ax.fill_between(nav.index, 0, 1, where=stress, transform=ax.get_xaxis_transform(),
                        color="#d9d7d0", alpha=0.45, linewidth=0,
                        label="Stress regime" if ax is ax1 else None)
    names = ["Buy & hold", "MA200 half", "Layered"]
    for name in names:
        ax1.plot(nav.index, nav[name], color=COLORS[name], linewidth=1.6, label=name)
        ax2.plot(dd.index, dd[name], color=COLORS[name], linewidth=1.3)
    ax1.set_yscale("log")
    lo, hi = ax1.get_ylim()
    nice = [0.25, 0.33, 0.5, 0.6, 0.7, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8]
    ax1.yaxis.set_major_locator(FixedLocator([v for v in nice if lo <= v <= hi]))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    # 終点ラベル：重ならないよう、縦位置（軸の割合）に最低間隔をとって並べる
    frac = {n: (np.log(nav[n].iloc[-1]) - np.log(lo)) / (np.log(hi) - np.log(lo)) for n in names}
    order = sorted(names, key=lambda n: frac[n])
    placed, gap = {}, 0.12
    for i, n in enumerate(order):
        placed[n] = frac[n] if i == 0 else max(frac[n], placed[order[i - 1]] + gap)
    shift = max(0.0, placed[order[-1]] - 0.97)
    for n in names:
        ax1.annotate(f"{n}  {nav[n].iloc[-1]:.2f}x\nMaxDD {dd[n].min():.0%}", xy=(1.0, placed[n] - shift),
                     xycoords="axes fraction", xytext=(6, 0), textcoords="offset points",
                     va="center", fontsize=8.3, color=INK, linespacing=1.3)
    ax1.set_ylabel("Growth of 1 (log scale)", color=MUTED, fontsize=9)
    fig.suptitle(title, x=0.10, y=0.985, ha="left", fontsize=11, color=INK)
    ax1.legend(frameon=False, fontsize=8.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0),
               labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    ax2.set_ylabel("Drawdown", color=MUTED, fontsize=9)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.subplots_adjust(left=0.10, right=0.80, top=0.89, bottom=0.07, hspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_distribution(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=SURFACE)
    panels = [("MaxDD", "Max drawdown: strategy minus buy & hold\n(right of 0 = shallower drawdown)", True),
              ("Sharpe", "Sharpe ratio: strategy minus buy & hold\n(right of 0 = better)", False)]
    for ax, (metric, title, pct) in zip(axes, panels):
        style(ax)
        diffs = {name: res[f"{name}|{metric}"] - res[f"Buy & hold|{metric}"] for name in ["MA200 half", "Layered"]}
        lo = min(d.min() for d in diffs.values())
        hi = max(d.max() for d in diffs.values())
        bins = np.linspace(lo, hi, 31)
        for name, d in diffs.items():
            ax.hist(d, bins=bins, histtype="step", color=COLORS[name], linewidth=1.8,
                    label=f"{name} (median {d.median():+.0%})" if pct else f"{name} (median {d.median():+.2f})")
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_ylabel("Simulations", color=MUTED, fontsize=9)
        if pct:
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    fig.suptitle(f"{N_SIMS} simulated markets with the same settings", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.12, wspace=0.25)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    pd.set_option("display.width", 120)
    print("1. 推定量 ÷ 真のボラティリティ（1.00 が正確）")
    print(estimator_table().to_string(), "\n")

    print(f"2. ポジション層：同じ設定のシミュレーション市場 {N_SIMS} 本（各 10 年、片道コスト 0.06%）")
    res = simulate_many()
    names = ["Buy & hold", "MA200 half", "Layered"]
    med = pd.DataFrame({n: {k: res[f"{n}|{k}"].median() for k in ["CAGR", "Vol", "Sharpe", "MaxDD"]}
                        for n in names}).T
    print("   中央値：")
    print(med.to_string(float_format=lambda v: f"{v:.3f}"))
    for n in ["MA200 half", "Layered"]:
        better_dd = (res[f"{n}|MaxDD"] > res["Buy & hold|MaxDD"]).mean()
        better_sr = (res[f"{n}|Sharpe"] > res["Buy & hold|Sharpe"]).mean()
        print(f"   {n:<11}: 最大ドローダウンが浅くなった割合 {better_dd:.0%}、シャープが上がった割合 {better_sr:.0%}")

    print("\n3. 合格基準を「平均リターンの差（Layered − Buy & hold）」に当てると")
    print(f"   z の中央値 {res['z'].median():.2f}、通過率 {res['passed'].mean():.1%}（基準：z ≥ 3 かつ前半・後半が同符号）")
    print("   → ポジション層は平均リターンを増やす仕組みではなく、下落の深さを抑える仕組み。")
    print("     何を主張したいかで検定する統計量を選ぶ（平均リターンではなく、ドローダウンやシャープ）。")

    gap = res["Layered|MaxDD"] - res["Buy & hold|MaxDD"]
    median_seed = int(res.loc[(gap - gap.median()).abs().idxmin(), "seed"])
    df, rets, _, _ = run_one(median_seed)
    out1 = ROOT / "docs" / "figures" / "demo_nav.png"
    out2 = ROOT / "docs" / "figures" / "demo_distribution.png"
    plot_path(df, rets, out1, f"Median case of {N_SIMS} simulations (simulated data, not a real market)")
    plot_distribution(res, out2)
    print(f"\n図を保存しました：{out1.relative_to(ROOT)}, {out2.relative_to(ROOT)}"
          f"（左は 200 本のうちドローダウン改善幅が中央値だった 1 本：seed {median_seed}）")


if __name__ == "__main__":
    main()
