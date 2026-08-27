# -*- coding: utf-8 -*-
"""
第四课升级版：行业龙头池 + 【独立双组合资金加权｜因子层面择时】
修复：合成净值NaN问题 + 可选权重平滑 + 增加最小仓位约束
重大升级：
原方案：单模型内部因子加权混合打分
新方案：【动量独立组合 + 低波独立组合】两套选股池分开运行
滚动IC信号 → 在资金层分配两个组合的资金权重，实现资金加权
1. 动量组合：每期独立选出TOP_N动量股票
2. 低波组合：每期独立选出TOP_N低波股票
3. w_mom(动量资金占比)、w_lowvol(低波资金占比)=1-w_mom
4. 最终收益 = w_mom * 动量组合当期收益 + w_lowvol * 低波组合当期收益
修复重点：合成净值起始NaN，perf_stats出现nan指标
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
END_DATE    = "20261231"     # 终点
LEADER_WIN  = 60             # 龙头判定: 60日相对强度
LEADER_N    = 3              # 每行业保留龙头数
TOP_N       = 5              # 【每个子组合】每期持仓数量
MIN_HISTORY_DAYS = 365       # 上市不足一年剔除
USE_LEADER  = True           # 行业龙头池开关

# ========== 【因子择时核心参数｜滚动IC设置｜优化阈值】 ==========
IC_ROLL_WIN = 120            # V2长窗口（V1对照仍用60）
IC_HOLD_PERIOD = 20          # IC预测周期：因子预测未来20日收益
IC_THRESH_UP   = 0.025       # 进入上限阈值
IC_THRESH_DOWN = 0           # V2下限阈值（V1原始版用 -0.018）

# V3迟滞带：IC >= HYST_UP 才切动量主导，IC <= HYST_DOWN 才切回低波主导
HYST_UP   = 0.025
HYST_DOWN = 0.0

# 权重上下限约束：避免完全单边
MIN_WEIGHT = 0.20   # 动量最低权重，不能低于该值
MAX_WEIGHT = 0.80   # 动量最高权重，不能高于该值
SMOOTH_WEIGHT = True # V2开启权重平滑（0.7当期+0.3上期）
# ========================================================


def calc_factor_weight_by_ic(ic_mean: float, th_up: float, th_down: float) -> float:
    """
    根据动量因子滚动IC均值计算【动量组合资金权重】 w_mom ∈ [MIN_WEIGHT,MAX_WEIGHT]
    ic_mean：滚动窗口平均IC；阈值参数化以便不同变体对照
    """
    if ic_mean >= th_up:
        raw_w = 1.0
    elif ic_mean <= th_down:
        raw_w = 0.0
    else:
        ratio = (ic_mean - th_down) / (th_up - th_down)
        raw_w = np.clip(ratio, 0.0, 1.0)
    # 施加上下限约束，避免完全单边
    w_mom = np.clip(raw_w, MIN_WEIGHT, MAX_WEIGHT)
    return w_mom


# 四个对照变体配置：同一对子组合净值，不同的资金权重方案
VARIANTS = {
    "V1原始IC加权":   dict(mode="ic",   ic_win=60,  th_up=0.025, th_down=-0.018, smooth=False),
    "V2平滑+长窗口":  dict(mode="ic",   ic_win=120, th_up=0.025, th_down=0.0,    smooth=True),
    "V3迟滞带切换":   dict(mode="hyst", ic_win=120),
    "V4固定50/50":    dict(mode="fixed"),
}


def build_daily_ic(factor_df: pd.DataFrame, ret_df: pd.DataFrame, hold_period: int):
    """
    预计算因子逐日IC（原始序列，滚动窗口由调用方决定，多窗口复用）
    :param factor_df: 因子面板 index=date, columns=code
    :param ret_df: 日收益面板
    :param hold_period: 预测未来N日收益
    return: 逐日IC序列 index=date
    """
    # 构造未来N期收益
    future_ret = ret_df.shift(-hold_period).rolling(hold_period).sum()

    ic_series = []
    dates = factor_df.index.tolist()
    for dt in dates:
        fac = factor_df.loc[dt].dropna()
        fr = future_ret.loc[dt].reindex(fac.index).dropna()
        common = fac.index.intersection(fr.index)
        if len(common) < 30:
            ic_series.append(np.nan)
            continue
        corr = fac.loc[common].corr(fr.loc[common])
        ic_series.append(corr)

    return pd.Series(ic_series, index=dates, name="ic")


def get_industry_leader_pool(date, syms, momL, industry):
    """公共函数：获取行业龙头候选池"""
    if not (USE_LEADER and industry):
        return syms
    s60 = momL.loc[date, syms]
    ind = pd.Series([industry.get(s, "未知") for s in s60.index], index=s60.index)
    pool = []
    for _, g in s60.groupby(ind):
        pool.extend(g.nlargest(min(LEADER_N, len(g))).index)
    return pool


def selector_momentum(momL, mom20, industry):
    """独立动量选股器：只输出动量TOP_N"""
    def selector(close, ret, date, blacklist, first_dates):
        # 基础过滤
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

        pool = get_industry_leader_pool(date, syms, momL, industry)
        score = ss.zscore(mom20.loc[date, pool].dropna())
        picked = score.nlargest(TOP_N)
        return picked
    return selector


def selector_lowvol(momL, vol20, industry):
    """独立低波选股器：只输出低波动TOP_N"""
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

        pool = get_industry_leader_pool(date, syms, momL, industry)
        score = ss.zscore(vol20.loc[date, pool].dropna())
        picked = score.nsmallest(TOP_N)
        return picked
    return selector


def build_variant_weights(cfg: dict, rebal_sorted: list, all_dates, ic_dict: dict):
    """
    按变体配置生成逐日【动量资金权重】表
    mode: ic=IC阈值线性映射 / hyst=迟滞带两态切换 / fixed=固定配比
    return: weight_df(index=date, col=w_mom), 大幅切换次数(|Δw|>0.1)
    """
    w_prev, state, rows = 0.5, None, []
    n_switch, last_w = 0, None

    for i, dt in enumerate(rebal_sorted):
        if cfg["mode"] == "fixed":
            w_mom = 0.5
        elif cfg["mode"] == "hyst":
            ic_t = ic_dict[cfg["ic_win"]].loc[dt]
            if not pd.isna(ic_t):
                if ic_t >= HYST_UP:
                    state = "up"          # 动量因子有效 → 动量主导
                elif ic_t <= HYST_DOWN:
                    state = "down"        # 跌破退出阈值才切回低波主导
            # 两阈值之间：维持上一状态（迟滞带核心）
            w_mom = {"up": MAX_WEIGHT, "down": MIN_WEIGHT}.get(state, 0.5)
        else:
            ic_t = ic_dict[cfg["ic_win"]].loc[dt]
            if pd.isna(ic_t):
                w_mom = 0.5
            else:
                w_mom = calc_factor_weight_by_ic(ic_t, cfg["th_up"], cfg["th_down"])

        # 权重平滑（可选）
        if cfg.get("smooth"):
            w_mom = 0.7 * w_mom + 0.3 * w_prev
        w_prev = w_mom
        if last_w is not None and abs(w_mom - last_w) > 0.1:
            n_switch += 1
        last_w = w_mom

        # 区间终点（最后一段含终点日，否则最后一日无权重→合成净值尾部NaN）
        if i + 1 < len(rebal_sorted):
            mask = (all_dates >= dt) & (all_dates < rebal_sorted[i+1])
        else:
            mask = all_dates >= dt
        for d in all_dates[mask]:
            rows.append((d, w_mom))

    w_df = pd.DataFrame(rows, columns=["date", "w_mom"]).set_index("date")
    return w_df, n_switch


def combine_nav_with_weights(nav_mom: pd.Series, nav_lowvol: pd.Series,
                             w_df: pd.DataFrame) -> pd.Series:
    """按逐日动量权重合成两条子组合净值（子组合各自已含交易成本）"""
    w = w_df["w_mom"].reindex(nav_mom.index).ffill().fillna(0.5)
    ret_mom = nav_mom.pct_change().fillna(0)
    ret_low = nav_lowvol.pct_change().fillna(0)
    combined_ret = w * ret_mom + (1 - w) * ret_low
    return (1 + combined_ret).cumprod()


def make_selector_regime(momL, mom20, vol20, regime_up, industry, defense):
    """原有离散策略选股器（对照组保留不变）"""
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

        pool = get_industry_leader_pool(date, syms, momL, industry)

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

    # --- 2. 因子面板 ---
    momL = close / close.shift(LEADER_WIN) - 1        # 60日强度(龙头筛选)
    mom20 = close / close.shift(ss.MOM_WIN) - 1       # 20日动量因子
    vol20 = ret.rolling(ss.VOL_WIN).std()             # 20日波动率

    # ========== 预计算动量因子逐日IC（因子择时核心，一次计算多窗口复用） ==========
    print("\n开始预计算动量因子逐日IC...")
    daily_ic = build_daily_ic(mom20, ret, IC_HOLD_PERIOD)
    # 防未来函数: t日IC用到t+20日收益，必须等评估期走完才能当信号用，
    # 滚动均值序列整体右移 IC_HOLD_PERIOD 个交易日
    ic_dict = {win: daily_ic.rolling(win).mean().shift(IC_HOLD_PERIOD)
               for win in (60, IC_ROLL_WIN)}
    print("滚动IC计算完成(已右移%d日防未来函数)" % IC_HOLD_PERIOD)

    # 对照组仍然保留旧的指数均线regime信号，方便对比
    idx = fetch_index_close()
    ma = idx.rolling(200).mean()
    regime_up = (idx > ma).reindex(close.index).ffill().fillna(False)

    rebal_dates = set(close.loc[trade_start:].groupby(
        close.loc[trade_start:].index.to_period("M"))
        .apply(lambda g: g.index[0]))

    navs, rows = {}, []

    # ====================== 新增：独立动量、独立低波子组合回测 ======================
    print("\n===== 回测独立动量子组合 =====")
    sel_mom = selector_momentum(momL, mom20, industry)
    nav_mom, _, _ = ss.run_backtest(panels, rebal_dates, first_dates, selector=sel_mom)
    nav_mom = nav_mom.loc[trade_start:]
    navs["纯动量组合"] = nav_mom

    print("\n===== 回测独立低波子组合 =====")
    sel_low = selector_lowvol(momL, vol20, industry)
    nav_lowvol, _, _ = ss.run_backtest(panels, rebal_dates, first_dates, selector=sel_low)
    nav_lowvol = nav_lowvol.loc[trade_start:]
    navs["纯低波组合"] = nav_lowvol

    # 资金加权合成：四个权重方案复用同一对子组合净值
    print("\n===== 对照实验：四种资金权重方案合成 =====")
    all_dates = nav_mom.index
    rebal_sorted = sorted(rebal_dates)
    weight_frames = {}
    for name, cfg in VARIANTS.items():
        w_df, n_switch = build_variant_weights(cfg, rebal_sorted, all_dates, ic_dict)
        nav_c = combine_nav_with_weights(nav_mom, nav_lowvol, w_df).loc[trade_start:]
        navs[name] = nav_c
        weight_frames[name] = w_df["w_mom"]
        print(f"{name}: 平均动量权重={w_df['w_mom'].mean():.2f} | 大幅切换(|Δw|>0.1)次数={n_switch}")
    pd.DataFrame(weight_frames).to_csv("ic_weight_variants.csv", encoding="utf-8-sig")
    print("四变体权重时序已保存 ic_weight_variants.csv")

    # ====================== 原有对照组回测 ======================
    variants_ctrl = {
        "A永远动量": None,
        "B熊市空仓": "cash",
        "C熊市低波": "lowvol",
    }
    for name, defense in variants_ctrl.items():
        print(f"\n===== 开始回测对照组: {name} =====")
        sel = make_selector_regime(momL, mom20, vol20, regime_up, industry, defense)
        nav, _, stops = ss.run_backtest(panels, rebal_dates, first_dates, selector=sel)
        nav = nav.loc[trade_start:]
        navs[name] = nav

    # --- 性能指标汇总输出 ---
    for name, nav in navs.items():
        # 过滤掉全NaN的净值曲线
        if nav.dropna().empty:
            print(f"警告：{name} 净值有效数据为空，跳过指标计算")
            continue
        p = ss.perf_stats(nav)
        rows.append((name, p["total"], p["cagr"], p["vol"],
                     p["sharpe"], p["mdd"]))

    # --- 4. 基准: 沪深300 买入持有 ---
    bench = idx.reindex(close.index).ffill().loc[trade_start:]
    bench = bench / bench.iloc[0]
    bp = ss.perf_stats(bench)

    print("\n========== 回测结果【双组合IC资金加权｜四变体对照实验】 ==========")
    print(f"{'变体':<16}{'总收益':>10}{'年化':>9}{'波动':>9}"
          f"{'夏普':>7}{'最大回撤':>10}")
    for name, total, cagr, vol, sharpe, mdd in rows:
        print(f"{name:<16}{total:>10.1%}{cagr:>9.1%}{vol:>9.1%}"
              f"{sharpe:>7.2f}{mdd:>10.1%}")
    print(f"{'沪深300':<16}{bp['total']:>10.1%}{bp['cagr']:>9.1%}"
          f"{bp['vol']:>9.1%}{bp['sharpe']:>7.2f}{bp['mdd']:>10.1%}")
    print("=" * 75)
    print("V1原始: 窗口60/阈值[-0.018,0.025]/无平滑; V2: 窗口120/阈值[0,0.025]/平滑开")
    print(f"V3迟滞带: IC>={HYST_UP}转动量主导, IC<={HYST_DOWN}切回低波主导; V4固定50/50")
    print(f"权重约束: 动量权重区间[{MIN_WEIGHT:.2f},{MAX_WEIGHT:.2f}]")

    # --- 5. 净值绘图 ---
    fig, ax = plt.subplots(figsize=(13, 7))
    color_map = {
        "V1原始IC加权": "#FB8C00",
        "V2平滑+长窗口": "#E53935",
        "V3迟滞带切换": "#8E24AA",
        "V4固定50/50": "#00897B",
        "纯动量组合": "#1E88E5",
        "纯低波组合": "#43A047",
    }
    for name, nav in navs.items():
        nav_valid = nav.dropna()
        if nav_valid.empty:
            continue
        lw = 1.8 if name.startswith("V") else 1.0
        c = color_map.get(name, None)
        ax.plot(nav_valid.index, nav_valid.values, label=name, linewidth=lw, color=c)
    ax.plot(bench.index, bench.values, label="沪深300", color="gray",
            linewidth=1.0, linestyle="--")
    ax.set_title("双组合IC资金加权对照实验｜V1~V4 vs C熊市低波")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("lesson4_ic_variants_result.png", dpi=120)
    print("\n净值图已保存: lesson4_ic_variants_result.png")


if __name__ == "__main__":
    main()