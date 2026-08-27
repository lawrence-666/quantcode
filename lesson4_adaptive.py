# -*- coding: utf-8 -*-
"""
第四课升级版: 行业龙头池 + 连续动态攻防配比（动量+低波平滑融合）
====================================================
原版本：牛熊二元硬切换（全动量 / 全低波 / 空仓 / 逆向）
升级版改进思路：
不再离散档位，基于沪深300相对200日均线偏离度做连续权重插值
w_momentum：进攻权重；w_lowvol = 1 - w_momentum
- dev >= DEV_UPPER → w_mom = 1.0 纯动量进攻
- dev <= DEV_LOWER → w_mom = 0.0 纯低波防守
- 中间区间线性平滑过渡

【本次修复重点1】
原始插值公式方向颠倒，导致策略逆势运行，现已修正

【本次修复重点2｜核心改动】
移除 fillna(0) 错误逻辑
采用【有效因子加权+动态权重归一】
缺失因子不参与加权，不再人为赋值0惩罚标的

【本次修复重点3】
总分计算完成后增加横截面二次zscore标准化，消除因子集合不一致带来的分布偏差

对比基准：
1. 动态混合策略（动量+低波平滑配比）
2. A永远动量（原对照组）
3. B熊市空仓
4. C熊市全低波
5. 沪深300买入持有

数据: 2012-01预热, 2013-01正式交易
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
DATA_START  = "20120101"     # 数据起点(预热+新股过滤基准)
TRADE_START = "20130101"     # 正式交易起点
END_DATE    = "20261231"     # 终点(实际到数据源最新日)
MA_WIN      = 200            # 行情状态均线
LEADER_WIN  = 60             # 龙头判定: 60日相对强度
LEADER_N    = 3              # 每行业保留龙头数
TOP_N       = 5              # 单因子每期候选股票数量
MIN_HISTORY_DAYS = 365       # 新股剔除: 上市不足一年不入选
USE_LEADER  = True           # False=关闭龙头池(退回全池)
MIN_VALID_FACTOR = 1         # 最少有效因子数量，建议>=1；谨慎可设2

# ========== 动态攻防配比核心参数 ==========
DEV_UPPER = 0.08     # 偏离上限: dev>8% → 满配动量
DEV_LOWER = -0.08    # 偏离下限: dev<-8% → 满配低波
# ========================================================


def calc_mix_weight(idx_price: float, ma_price: float) -> float:
    """
    根据指数相对均线偏离度，计算动量权重 w_momentum
    dev = (idx - ma) / ma
    返回 w_momentum ∈ [0,1]
    ✅ 修复：市场越强(dev越大)，动量权重越高
    """
    dev = (idx_price - ma_price) / ma_price
    if dev >= DEV_UPPER:
        return 1.0
    if dev <= DEV_LOWER:
        return 0.0
    # 【修复】原始公式方向颠倒，这里替换为正向插值
    ratio = (dev - DEV_LOWER) / (DEV_UPPER - DEV_LOWER)
    return np.clip(ratio, 0.0, 1.0)


def make_selector_dynamic(momL, mom20, vol20, idx, ma, industry):
    """
    动态融合选股器：动量得分 & 低波得分加权混合
    ✅ 改造：有效因子动态加权归一，缺失因子不填充0、不参与计算
    ✅ 新增：总分截面二次标准化
    """
    def selector(close, ret, date, blacklist, first_dates):
        # ---- 1) 候选基础过滤 ----
        valid = momL.loc[date].notna() & close.loc[date].notna()
        syms = []
        for s in valid[valid].index:
            if s in blacklist:
                continue
            fd = first_dates[s] if s in first_dates.index else pd.NaT
            if pd.isna(fd) or (date - fd).days < MIN_HISTORY_DAYS:
                continue
            syms.append(s)
        if len(syms) < TOP_N + 1:
            return pd.Series(dtype=float)

        # ---- 2) 行业龙头池筛选 ----
        if USE_LEADER and industry:
            s60 = momL.loc[date, syms]
            ind = pd.Series([industry.get(s, "未知") for s in s60.index],
                            index=s60.index)
            pool = []
            for _, g in s60.groupby(ind):
                pool.extend(g.nlargest(min(LEADER_N, len(g))).index)
        else:
            pool = syms

        # ---- 3) 获取当前市场偏离度，计算攻防权重 ----
        idx_t = idx.loc[date]
        ma_t = ma.loc[date]
        dev = 0.0
        if pd.isna(idx_t) or pd.isna(ma_t):
            w_mom = 1.0
        else:
            dev = (idx_t - ma_t) / ma_t
            w_mom = calc_mix_weight(idx_t, ma_t)
        w_lowvol = 1.0 - w_mom

        # ---- 4) 分别计算动量、低波标准化得分（保留NaN，不fillna！） ----
        score_mom = ss.zscore(mom20.loc[date, pool].dropna())
        score_lowvol = -ss.zscore(vol20.loc[date, pool].dropna())  # 波动率越小得分越高

        # 合并两个因子候选标的
        all_syms = list(set(score_mom.index) | set(score_lowvol.index))
        score_mom = score_mom.reindex(all_syms)
        score_lowvol = score_lowvol.reindex(all_syms)

        # ========== 核心改造：有效因子动态加权归一 ==========
        df = pd.DataFrame({
            "mom": score_mom,
            "lowvol": score_lowvol
        })
        weight_series = pd.Series({
            "mom": w_mom,
            "lowvol": w_lowvol
        })

        # 分子：有效因子 × 对应权重
        numerator = (df * weight_series).sum(axis=1)
        # 分母：当前股票有效的因子权重之和
        denominator = (~df.isna() * weight_series).sum(axis=1)
        # 有效因子计数
        valid_cnt = (~df.isna()).sum(axis=1)

        # 动态归一得分；有效因子不足或分母为0标记为NaN，直接剔除
        total_score = np.where(
            (denominator > 0) & (valid_cnt >= MIN_VALID_FACTOR),
            numerator / denominator,
            np.nan
        )
        total_score = pd.Series(total_score, index=df.index)
        total_score = total_score.dropna()

        if len(total_score) < 1:
            return pd.Series(dtype=float)

        # ====================== 【新增】截面二次标准化 ======================
        # 对当期加权后的总分再次zscore，抹平不同股票可用因子集合带来的分布差异
        total_score = ss.zscore(total_score)
        # ==================================================================

        picked = total_score.nlargest(TOP_N)

        print(f"【{date.date()}】偏离dev={dev:.3f} 动量权重={w_mom:.2f} 低波权重={w_lowvol:.2f}, 持仓候选:{list(picked.index)}")
        return picked
    return selector


def make_selector_regime(momL, mom20, vol20, regime_up, industry, defense):
    """原有离散策略选股器（保留，用于对照）"""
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
        if len(syms) < TOP_N + 1:
            return pd.Series(dtype=float)

        if USE_LEADER and industry:
            s60 = momL.loc[date, syms]
            ind = pd.Series([industry.get(s, "未知") for s in s60.index],
                            index=s60.index)
            pool = []
            for _, g in s60.groupby(ind):
                pool.extend(g.nlargest(min(LEADER_N, len(g))).index)
        else:
            pool = syms

        if regime_up.loc[date]:
            score = ss.zscore(mom20.loc[date, pool].dropna())
            return score.nlargest(TOP_N)
        if defense == "cash":
            return pd.Series(dtype=float)
        if defense == "lowvol":
            score = ss.zscore(vol20.loc[date, pool].dropna())
            return score.nsmallest(TOP_N)
        if defense == "contra":
            score = ss.zscore(mom20.loc[date, pool].dropna())
            return score.nsmallest(TOP_N)
        score = ss.zscore(mom20.loc[date, pool].dropna())
        return score.nlargest(TOP_N)
    return selector


def main():
    # --- 1. 股票池与数据 ---
    cons, source = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    industry = fetch_industry_map() if USE_LEADER else {}
    if USE_LEADER and industry:
        hit = sum(1 for c in universe if c in industry)
        print(f"行业分类: {len(industry)} 只映射, 池内覆盖 {hit}/{len(universe)}")
    elif USE_LEADER:
        print("[警告] 无行业分类, 龙头池降级为全池")

    panels = ss.build_panels(universe, DATA_START, END_DATE)
    close = panels["close"]
    ret = close.pct_change()
    first_dates = close.apply(lambda s: s.first_valid_index())
    trade_start = close.index[close.index >= pd.Timestamp(TRADE_START)][0]
    print(f"\n面板: {close.index[0].date()} ~ {close.index[-1].date()} | "
          f"{close.shape[1]} 只 | 交易起点 {trade_start.date()}")

    # --- 2. 因子面板与指数均线 ---
    momL = close / close.shift(LEADER_WIN) - 1        # 60日强度(选龙头)
    mom20 = close / close.shift(ss.MOM_WIN) - 1       # 20日动量(选股打分)
    vol20 = ret.rolling(ss.VOL_WIN).std()             # 20日波动率

    idx = fetch_index_close()
    ma = idx.rolling(MA_WIN).mean()
    regime_up = (idx > ma).reindex(close.index).ffill().fillna(False)
    n_up = int(regime_up.loc[trade_start:].groupby(
        regime_up.loc[trade_start:].index.to_period("M")).first().sum())
    n_all = len(regime_up.loc[trade_start:].index.to_period("M").unique())
    print(f"行情状态: {n_all} 个月中 {n_up} 个月为牛市状态"
          f"(指数>{MA_WIN}日均线)\n")

    rebal_dates = set(close.loc[trade_start:].groupby(
        close.loc[trade_start:].index.to_period("M"))
        .apply(lambda g: g.index[0]))

    # --- 3. 回测列表：新增【动态混合策略】作为重点观测对象 ---
    variants = {
        "动态攻防混合": "dynamic",
        "A永远动量": None,
        "B熊市空仓": "cash",
        "C熊市低波": "lowvol",
    }
    navs, rows = {}, []

    for name, defense in variants.items():
        print(f"\n===== 开始回测变体: {name} =====")
        if defense == "dynamic":
            sel = make_selector_dynamic(momL, mom20, vol20, idx, ma, industry)
        else:
            sel = make_selector_regime(momL, mom20, vol20, regime_up, industry, defense)

        nav, _, stops = ss.run_backtest(panels, rebal_dates, first_dates,
                                        selector=sel)
        nav = nav.loc[trade_start:]
        navs[name] = nav
        p = ss.perf_stats(nav)
        rows.append((name, p["total"], p["cagr"], p["vol"],
                     p["sharpe"], p["mdd"], len(stops)))

    # --- 4. 基准: 沪深300 买入持有 ---
    bench = idx.reindex(close.index).ffill().loc[trade_start:]
    bench = bench / bench.iloc[0]
    bp = ss.perf_stats(bench)

    print("\n========== 长样本回测结果 (有效因子归一 + 总分二次标准化版本) ==========")
    print(f"{'变体':<12}{'总收益':>10}{'年化':>9}{'波动':>9}"
          f"{'夏普':>7}{'最大回撤':>10}{'止损次数':>9}")
    for name, total, cagr, vol, sharpe, mdd, nstop in rows:
        print(f"{name:<12}{total:>10.1%}{cagr:>9.1%}{vol:>9.1%}"
              f"{sharpe:>7.2f}{mdd:>10.1%}{nstop:>9}")
    print(f"{'沪深300':<12}{bp['total']:>10.1%}{bp['cagr']:>9.1%}"
          f"{bp['vol']:>9.1%}{bp['sharpe']:>7.2f}{bp['mdd']:>10.1%}")
    print("=" * 70)
    print("注: 当前成分股回测，幸存者偏差放大；结果相对排序更有参考意义")
    print(f"动态配比参数：DEV_UPPER={DEV_UPPER:.2f}, DEV_LOWER={DEV_LOWER:.2f}")
    print(f"打分规则：缺失因子不参与加权，最少有效因子={MIN_VALID_FACTOR}；总分执行截面二次zscore标准化")

    # --- 5. 净值图 ---
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for name, nav in navs.items():
        ax.plot(nav.index, nav.values, label=name, linewidth=1.2)
    ax.plot(bench.index, bench.values, label="沪深300", color="gray",
            linewidth=1.0, linestyle="--")
    ax.set_title("第四课升级版：行业龙头池 + 连续动态攻防配比【有效因子归一+二次标准化】")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("lesson4_result.png", dpi=120)
    print("\n净值图已保存: lesson4_result.png (对数轴)")


if __name__ == "__main__":
    main()