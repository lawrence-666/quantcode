# -*- coding: utf-8 -*-
"""
第三课: 单因子检验 —— IC/ICIR + 分层回测
====================================================
回答核心问题: 动量、低波这些因子到底是真有效，还是运气？

方法:
  1. IC   : 每个调仓日，因子值与下一期收益的 Spearman 秩相关
  2. ICIR : IC均值 / IC标准差，衡量因子预测的稳定性
  3. 分层 : 按因子值分 5 组(Q1低~Q5高)，看各组净值是否单调、
            多空价差(Q5-Q1)是否显著

防未来函数: 因子用 t 日收盘数据计算，收益取 t -> 下一调仓日
数据: 复用第二课缓存(沪深300池, 2022-01 起, 无需重新下载)

运行: .venv\\Scripts\\python.exe -X utf8 lesson3_factor_test.py
输出: 控制台因子体检报告 + lesson3_report.png(各组净值曲线)
"""

import numpy as np
import pandas as pd

import stock_selection as ss
from stock_pool import fetch_index_cons, filter_st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 可修改参数 ======================
DATA_START = "20220101"      # 数据起点(因子预热)，复用第二课缓存
TEST_START = "20230101"      # 因子检验期起点
END_DATE   = "20251231"
MIN_STOCKS = 30              # 单期有效股票数下限，不足则该期不参与统计
MIN_HISTORY_DAYS = 365       # 上市不足一年的股票不参与(同第二课)

# 待检验因子: {名称: (中文说明, 计算函数(收盘面板,收益面板,成交量面板))}
FACTORS = {
    "mom20":  ("20日动量: 过去20日涨幅",
               lambda c, r, v: c / c.shift(20) - 1),
    "mom5":   ("5日动量: 检验A股短期反转(预期IC为负)",
               lambda c, r, v: c / c.shift(5) - 1),
    "vol20":  ("20日波动率: 低波异象(预期IC为负)",
               lambda c, r, v: r.rolling(20).std()),
    "turn20": ("相对成交量: 当日量/20日均量, 热度代理",
               lambda c, r, v: v / v.rolling(20).mean()),
}
# ========================================================


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman 秩相关 = 秩次后的 Pearson 相关（不依赖 scipy）。"""
    return a.rank().corr(b.rank())


def main():
    # --- 1. 数据准备（全部复用第二课缓存）---
    cons, source = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    panels = ss.build_panels(universe, DATA_START, END_DATE)
    close, volume = panels["close"], panels["volume"]
    ret = close.pct_change()
    first_dates = close.apply(lambda s: s.first_valid_index())
    print(f"因子检验: 池 {close.shape[1]} 只 | 检验期 {TEST_START} ~ {END_DATE}")
    print(f"面板区间: {close.index[0].date()} ~ {close.index[-1].date()}\n")

    # --- 2. 调仓日序列(每月首个交易日)与下一期映射 ---
    all_rebal = sorted(close.groupby(close.index.to_period("M"))
                       .apply(lambda g: g.index[0]))
    test_rebal = [d for d in all_rebal if d >= pd.Timestamp(TEST_START)]
    pairs = [(test_rebal[i], test_rebal[i + 1])
             for i in range(len(test_rebal) - 1)]
    print(f"检验期数: {len(pairs)} 个月度区间\n")

    close_f = close.ffill()          # 停牌价格冻结，用作收益计算基准
    years = len(pairs) / 12

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    summary = []

    for ax, (fname, (desc, fn)) in zip(axes.flat, FACTORS.items()):
        fpanel = fn(close, ret, volume)
        ics, group_navs = [], {g: 1.0 for g in range(5)}
        group_rets = {g: [] for g in range(5)}
        used, ends = [], []                 # 实际参与统计的期(跳期时不错位)

        for t, t_next in pairs:
            # --- 因子值(只用 ≤t 数据) 与前瞻收益(t->t_next) ---
            f = fpanel.loc[t]
            fwd = close_f.loc[t_next] / close_f.loc[t] - 1
            valid = (f.notna() & fwd.notna()
                     & close.loc[t].notna())            # t 日必须在交易
            for sym in valid[valid].index:              # 新股剔除
                fd = first_dates[sym] if sym in first_dates.index else pd.NaT
                if pd.isna(fd) or (t - fd).days < MIN_HISTORY_DAYS:
                    valid[sym] = False
            if valid.sum() < MIN_STOCKS:
                continue
            fv, rv = f[valid], fwd[valid]
            used.append(t)
            ends.append(t_next)

            # --- IC ---
            ics.append(spearman(fv, rv))

            # --- 分层: 按因子值分 5 组，等权持有到下一调仓日 ---
            grp = pd.qcut(fv.rank(method="first"), 5, labels=False)
            for g in range(5):
                r_g = rv[grp == g].mean()
                group_navs[g] *= (1 + r_g)
                group_rets[g].append(r_g)

        ics = pd.Series(ics, index=used)
        ic_mean, ic_std = ics.mean(), ics.std()
        icir = ic_mean / ic_std if ic_std > 0 else 0
        pos_ratio = (ics > 0).mean()
        g_ann = {g: group_navs[g] ** (1 / years) - 1 for g in range(5)}
        spread = g_ann[4] - g_ann[0]
        # 组间单调性: 组序号与组收益的秩相关(±1 为完全单调)
        mono = spearman(pd.Series(list(g_ann.values())),
                        pd.Series(range(5)))
        summary.append((fname, ic_mean, icir, pos_ratio, spread, mono))

        print(f"---- {fname}: {desc} ----")
        print(f"IC均值 {ic_mean:+.4f} | ICIR {icir:+.2f} | "
              f"IC>0占比 {pos_ratio:.0%}")
        print("分组年化: " + " ".join(f"Q{g+1} {g_ann[g]:+7.2%}"
                                      for g in range(5)))
        print(f"多空价差(Q5-Q1) {spread:+.2%} | 组间单调性 {mono:+.2f}\n")

        # 净值曲线(逐期累积)
        nav_hist = {g: [1.0] for g in range(5)}
        for g in range(5):
            for r_g in group_rets[g]:
                nav_hist[g].append(nav_hist[g][-1] * (1 + r_g))
        xs = used + [ends[-1]]              # 每期起点 + 最后一期终点
        for g in range(5):
            ax.plot(xs, nav_hist[g], label=f"Q{g+1}", linewidth=1.2)
        ax.set_title(f"{fname}  IC均值={ic_mean:+.3f} ICIR={icir:+.2f}",
                     fontsize=10)
        ax.legend(fontsize=8, ncol=5, loc="upper left")
        ax.grid(alpha=0.3)

    # --- 汇总体检表 ---
    print("========== 因子体检汇总表 ==========")
    print(f"{'因子':<8}{'IC均值':>8}{'ICIR':>8}{'IC>0':>7}"
          f"{'多空价差':>10}{'单调性':>8}")
    for fname, ic_mean, icir, pos_ratio, spread, mono in summary:
        print(f"{fname:<8}{ic_mean:>+8.4f}{icir:>+8.2f}"
              f"{pos_ratio:>7.0%}{spread:>+10.2%}{mono:>+8.2f}")
    print("====================================")
    print("经验阈值: |IC均值|>0.03 有信号, ICIR>0.5 稳定, |单调性|>0.8 分组健康")
    print("注意: 样本仅约 %d 期，结论供参考，需换时段/换池复核(样本外验证)"
          % len(pairs))

    fig.suptitle("单因子分层回测 (沪深300, 2023-2025, 月度)", fontsize=12)
    fig.tight_layout()
    fig.savefig("lesson3_report.png", dpi=120)
    print("\n图表已保存: lesson3_report.png")


if __name__ == "__main__":
    main()
