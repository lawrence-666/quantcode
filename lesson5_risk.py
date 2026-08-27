# -*- coding: utf-8 -*-
"""
第五课: 组合优化与风险控制 —— 解决 -78.8% 回撤
====================================================
第四课遗留: C熊市低波年化 17.4%，但最大回撤仍 -78.8%。
回撤三层来源: 市场风险(满仓β) / 集中度风险(5只持仓) / 波动错配(高波动期满仓)
本课两个工具:
  1. 分散化实验 : TOP_N 5→10→20→30，观察回撤/收益/夏普的变化
  2. 波动率目标化: 总仓位 = 目标波动率 / 组合已实现波动率（连续仓位管理，
     回答第四课思考题——攻防配比不再是 MA200 的 0/1 开关，而是随行情连续变化）
底座策略: C熊市低波（牛市选动量龙头、熊市选低波龙头，MA200 判定状态）
风控约束: 仓位信号滞后一日生效（无未来函数），仓位变动按买卖成本计费
"""

import numpy as np
import pandas as pd

import stock_selection as ss
from stock_pool import fetch_index_cons, filter_st, fetch_industry_map
from lesson4_regime_probe import fetch_index_close

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 可修改参数 ======================
DATA_START  = "20120101"     # 数据起点(预热)
TRADE_START = "20130101"     # 正式交易起点
END_DATE    = "20261231"     # 终点
LEADER_WIN  = 60             # 龙头判定: 60日相对强度
LEADER_N    = 3              # 每行业保留龙头数
MIN_HISTORY_DAYS = 365       # 上市不足一年剔除
USE_LEADER  = True           # 行业龙头池开关

# --- 实验1: 分散化扫描 ---
TOPN_SWEEP = [5, 10, 20, 30]   # 每期持仓数量（可继续加大）

# --- 实验2: 波动率目标化（可替换点） ---
TARGET_VOL  = 0.25           # 目标年化波动率(机构常用 15%~25%)
POS_VOL_WIN = 20             # 已实现波动率的估计窗口(交易日)
MAX_POS     = 1.0            # 仓位上限(1.0=不加杠杆)
MIN_POS     = 0          # 仓位下限(避免清仓式择时)
# ========================================================


def get_industry_leader_pool(date, syms, momL, industry):
    """行业龙头候选池（第四课同款）"""
    if not (USE_LEADER and industry):
        return syms
    s60 = momL.loc[date, syms]
    ind = pd.Series([industry.get(s, "未知") for s in s60.index], index=s60.index)
    pool = []
    for _, g in s60.groupby(ind):
        pool.extend(g.nlargest(min(LEADER_N, len(g))).index)
    return pool


def make_selector_c(top_n, momL, mom20, vol20, regime_up, industry):
    """C熊市低波选股器(第四课最优变体)，持仓数 top_n 参数化"""
    def selector(close, ret, date, blacklist, first_dates):
        valid = momL.loc[date].notna() & close.loc[date].notna()
        syms = []
        for s in valid[valid].index:
            if s in blacklist:
                continue
            fd = first_dates[s] if s in first_dates.index else pd.NaT
            if pd.isna(fd) or (date - fd).days < MIN_HISTORY_DAYS:
                continue
            syms.append(s)
        if len(syms) < top_n + 1:
            return pd.Series(dtype=float)

        pool = get_industry_leader_pool(date, syms, momL, industry)
        if regime_up.loc[date]:                       # 牛市: 动量进攻
            score = ss.zscore(mom20.loc[date, pool].dropna())
            return score.nlargest(top_n)
        score = ss.zscore(vol20.loc[date, pool].dropna())  # 熊市: 低波防守
        return score.nsmallest(top_n)
    return selector


def vol_target_overlay(nav: pd.Series, target_vol: float = TARGET_VOL,
                       vol_win: int = POS_VOL_WIN,
                       min_pos: float = MIN_POS,
                       max_pos: float = MAX_POS):
    """波动率目标化仓位覆盖层（组合级现金管理，数学上精确）

    仓位 = 目标波动率 / 已实现波动率。信号 t-1 日收盘计算、t 日生效
    （shift(1) 防未来函数）；仓位变动按买入/卖出单边成本计费。
    return: 叠加后的净值, 逐日仓位序列
    """
    r = nav.pct_change().fillna(0.0)
    #real_vol = r.rolling(vol_win).std() * np.sqrt(252)      # 已实现年化波动
    real_vol = r.ewm(span=POS_VOL_WIN).std() * np.sqrt(252)
    pos = (target_vol / real_vol).clip(min_pos, max_pos)
    pos = pos.shift(1).fillna(min_pos)                      # 滞后一日生效
    dpos = pos.diff().fillna(0.0)
    cost = dpos.clip(lower=0) * ss.BUY_COST + (-dpos).clip(lower=0) * ss.SELL_COST
    r_vt = pos * r - cost
    nav_vt = (1 + r_vt).cumprod()
    return nav_vt, pos


def main():
    # --- 1. 股票池与数据 ---
    cons, source = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    industry = fetch_industry_map() if USE_LEADER else {}
    if USE_LEADER and industry:
        hit = sum(1 for c in universe if c in industry)
        print(f"行业分类: {len(industry)} 只映射, 池内覆盖 {hit}/{len(universe)}")

    panels = ss.build_panels(universe, DATA_START, END_DATE)
    close = panels["close"]
    ret = close.pct_change()
    first_dates = close.apply(lambda s: s.first_valid_index())
    trade_start = close.index[close.index >= pd.Timestamp(TRADE_START)][0]
    print(f"\n面板: {close.index[0].date()} ~ {close.index[-1].date()} | "
          f"{close.shape[1]} 只 | 交易起点 {trade_start.date()}")

    # --- 2. 因子与行情状态面板 ---
    momL = close / close.shift(LEADER_WIN) - 1
    mom20 = close / close.shift(ss.MOM_WIN) - 1
    vol20 = ret.rolling(ss.VOL_WIN).std()
    idx = fetch_index_close()
    ma = idx.rolling(200).mean()
    regime_up = (idx > ma).reindex(close.index).ffill().fillna(False)

    rebal_dates = set(close.loc[trade_start:].groupby(
        close.loc[trade_start:].index.to_period("M"))
        .apply(lambda g: g.index[0]))

    # --- 3. 实验1: 分散化扫描（C熊市低波 × 不同持仓数） ---
    navs, rows = {}, []
    for n in TOPN_SWEEP:
        print(f"\n===== 回测 C熊市低波 | TOP_N={n} =====")
        sel = make_selector_c(n, momL, mom20, vol20, regime_up, industry)
        nav, _, _ = ss.run_backtest(panels, rebal_dates, first_dates, selector=sel)
        nav = nav.loc[trade_start:]
        navs[f"C低波N{n}"] = nav

        # 实验2: 每个持仓数再叠加波动率目标化
        nav_vt, pos = vol_target_overlay(nav)
        navs[f"C低波N{n}+波动目标"] = nav_vt
        for tag, series in [(f"C低波N{n}", nav), (f"C低波N{n}+波动目标", nav_vt)]:
            p = ss.perf_stats(series)
            rows.append((tag, p["total"], p["cagr"], p["vol"],
                         p["sharpe"], p["mdd"]))
        print(f"  TOP_N={n} 波动目标化: 平均仓位={pos.mean():.2f}, "
              f"仓位<0.5的天数占比={(pos < 0.5).mean():.1%}")

    # --- 4. 基准: 沪深300 买入持有 ---
    bench = idx.reindex(close.index).ffill().loc[trade_start:]
    bench = bench / bench.iloc[0]
    bp = ss.perf_stats(bench)

    print("\n========== 第五课结果【分散化 × 波动率目标化】 ==========")
    print(f"{'变体':<20}{'总收益':>10}{'年化':>9}{'波动':>9}"
          f"{'夏普':>7}{'最大回撤':>10}")
    for name, total, cagr, vol, sharpe, mdd in rows:
        print(f"{name:<20}{total:>10.1%}{cagr:>9.1%}{vol:>9.1%}"
              f"{sharpe:>7.2f}{mdd:>10.1%}")
    print(f"{'沪深300':<20}{bp['total']:>10.1%}{bp['cagr']:>9.1%}"
          f"{bp['vol']:>9.1%}{bp['sharpe']:>7.2f}{bp['mdd']:>10.1%}")
    print("=" * 75)
    print(f"波动目标参数: 目标波动={TARGET_VOL:.0%}, 估计窗口={POS_VOL_WIN}日, "
          f"仓位区间[{MIN_POS:.2f},{MAX_POS:.2f}]")

    # --- 5. 绘图: 净值对比 + 仓位时序（连续 vs MA200开关） ---
    n_show = TOPN_SWEEP[-1]
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    for tag in [f"C低波N{TOPN_SWEEP[0]}", f"C低波N{n_show}",
                f"C低波N{n_show}+波动目标"]:
        nav_valid = navs[tag].dropna()
        ax.plot(nav_valid.index, nav_valid.values, label=tag, linewidth=1.6)
    ax.plot(bench.index, bench.values, label="沪深300", color="gray",
            linewidth=1.0, linestyle="--")
    ax.set_yscale("log")
    ax.set_title("第五课: 分散化 + 波动率目标化 | 解决回撤问题")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 下子图: 波动目标仓位(连续) vs MA200牛市状态(0/1开关)
    ax2 = axes[1]
    _, pos_show = vol_target_overlay(navs[f"C低波N{n_show}"])
    regime_show = regime_up.loc[trade_start:].astype(float)
    ax2.plot(pos_show.index, pos_show.values, color="#E53935",
             linewidth=1.0, label="波动目标仓位(连续)")
    ax2.fill_between(regime_show.index, 0, regime_show.values,
                     color="#90CAF9", alpha=0.4, label="MA200牛市状态(0/1)")
    ax2.set_ylim(-0.05, 1.15)
    ax2.set_ylabel("仓位/状态")
    ax2.legend(fontsize=9, loc="lower left")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("lesson5_result.png", dpi=120)
    print("\n净值图已保存: lesson5_result.png")


if __name__ == "__main__":
    main()
