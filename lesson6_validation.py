# -*- coding: utf-8 -*-
"""
第六课: 样本外验证与参数稳健性 —— 回测成绩有几分是真的？
====================================================
问题: 第五课的参数(TOP_N=10, TARGET_VOL=25%)是从全样本挑的"最优解"，
      含样本内选择偏差(考完试再看答案)。本课回答: 这成绩实盘还能剩多少？
工具:
  1. 参数敏感性地形图: TOP_N × TARGET_VOL 全网格夏普 → 高原还是孤峰？
  2. 滚动向前验证(Walk-Forward): 过去4年选参数→未来1年检验，逐段前推，
     检验段拼接 = 策略真实能力的无偏估计
效率设计: 波动目标化是净值后处理只依赖TARGET_VOL，每个TOP_N的净值可复用于
      全部TARGET_VOL组合。
严格模式(STRICT_WF=True, 生产级): 选股也放进折叠循环内——每一折用截至检验年末
      的数据重建面板/清洗/因子/行情状态再回测，任何环节都不允许用未来信息
      (旧版清洗跳变修复用全期中位数，是真实的微小未来信息)。
      快速模式(False): 选股全期预计算+参数层滚动(课程简化版，因引擎因果性
      数值上与严格版高度接近，可作为对照)。
剩余诚实声明: 行业映射用今日快照回溯历史，免费源无历史行业数据，无法as-of。
底座: C熊市低波(龙头池+MA200状态切换) + EWMA波动率目标化
"""

import numpy as np
import pandas as pd

import stock_selection as ss
from stock_pool import fetch_index_cons, filter_st, fetch_industry_map
from lesson4_regime_probe import fetch_index_close
from lesson5_risk import make_selector_c

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 可修改参数 ======================
DATA_START  = "20120101"
TRADE_START = "20130101"
END_DATE    = "20261231"
LEADER_WIN  = 60
LEADER_N    = 3
MIN_HISTORY_DAYS = 365

# --- 参数网格（敏感性地形图 + walk-forward 候选集） ---
TOPN_GRID = [5, 10, 15, 20]                 # 持仓数候选
TVOL_GRID = [0.15, 0.20, 0.25, 0.30, 0.35]  # 目标波动率候选

# --- 波动率目标化（与第五课改进版一致: EWMA） ---
POS_VOL_SPAN = 20            # EWMA span
MAX_POS      = 1.0
MIN_POS      = 0.20

# --- Walk-Forward 设置 ---
TRAIN_YEARS = 4                          # 训练窗口(年)
TEST_YEARS  = list(range(2017, 2027))    # 逐年检验段(2026为不完整年)
BASELINE_KEY = (10, 0.25)                # 固定参数对照(第五课的选择)
STRICT_WF   = True                       # True=严格as-of(慢,生产级) / False=预计算快速版
# ========================================================


def overlay_vt(nav: pd.Series, tvol: float) -> pd.Series:
    """EWMA波动率目标化覆盖层（第五课同款: 信号滞后一日+变动计费）"""
    r = nav.pct_change().fillna(0.0)
    real_vol = r.ewm(span=POS_VOL_SPAN).std() * np.sqrt(252)
    pos = (tvol / real_vol).clip(MIN_POS, MAX_POS)
    pos = pos.shift(1).fillna(MIN_POS)
    dpos = pos.diff().fillna(0.0)
    cost = dpos.clip(lower=0) * ss.BUY_COST + (-dpos).clip(lower=0) * ss.SELL_COST
    return (1 + pos * r - cost).cumprod()


def seg_sharpe(nav_full: pd.Series, start, end) -> float:
    """区间夏普（截取后重新基准化为1）"""
    seg = nav_full.loc[pd.Timestamp(start) - pd.Timedelta(days=10):
                       pd.Timestamp(end)]
    if len(seg) < 40:
        return np.nan
    r = seg.pct_change()
    r = r[r.index >= pd.Timestamp(start)].dropna()
    if len(r) < 40 or r.std() == 0:
        return np.nan
    return r.mean() / r.std() * np.sqrt(252)


def seg_returns(nav_full: pd.Series, start, end) -> pd.Series:
    """区间逐日收益（用区间前一日做基准，不丢首日的真实涨跌）"""
    seg = nav_full.loc[pd.Timestamp(start) - pd.Timedelta(days=10):
                       pd.Timestamp(end)]
    r = seg.pct_change()
    return r[r.index >= pd.Timestamp(start)].dropna()


def build_fold_assets(universe: dict, end: str):
    """严格as-of: 重建截至 end 的完整管线(面板/清洗/因子/行情状态)。

    与全量管线的区别: build_panels 的跳变修复/坏段判定只基于截至 end 的
    价格分布，不再使用未来信息。指数均线状态在历史各日同样只用当时数据。
    """
    panels = ss.build_panels(universe, DATA_START, end)
    close = panels["close"]
    ret = close.pct_change()
    first_dates = close.apply(lambda s: s.first_valid_index())
    momL = close / close.shift(LEADER_WIN) - 1
    mom20 = close / close.shift(ss.MOM_WIN) - 1
    vol20 = ret.rolling(ss.VOL_WIN).std()
    idx = fetch_index_close()                    # 全历史缓存，下方只取历史值
    ma = idx.rolling(200).mean()
    regime_up = (idx > ma).reindex(close.index).ffill().fillna(False)
    return panels, close, ret, first_dates, momL, mom20, vol20, regime_up


def main():
    # --- 1. 股票池与行业映射（历史行业快照免费源不可得，全程共用今日映射） ---
    cons, source = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    industry = fetch_industry_map()
    if industry:
        hit = sum(1 for c in universe if c in industry)
        print(f"行业分类: {len(industry)} 只映射, 池内覆盖 {hit}/{len(universe)}")

    # 基准指数与全量面板(对照组/严格版最后一折复用)
    idx = fetch_index_close()
    bench_idx = idx.loc[idx.index >= pd.Timestamp(TRADE_START)]
    bench_idx = bench_idx / bench_idx.iloc[0]

    # 快速模式: 选股全期预计算一次
    raw_navs = {}
    if not STRICT_WF:
        panels = ss.build_panels(universe, DATA_START, END_DATE)
        close = panels["close"]
        ret = close.pct_change()
        first_dates = close.apply(lambda s: s.first_valid_index())
        trade_start = close.index[close.index >= pd.Timestamp(TRADE_START)][0]
        print(f"\n面板: {close.index[0].date()} ~ {close.index[-1].date()} | "
              f"{close.shape[1]} 只 | 交易起点 {trade_start.date()}")
        momL = close / close.shift(LEADER_WIN) - 1
        mom20 = close / close.shift(ss.MOM_WIN) - 1
        vol20 = ret.rolling(ss.VOL_WIN).std()
        ma = idx.rolling(200).mean()
        regime_up = (idx > ma).reindex(close.index).ffill().fillna(False)
        rebal_dates = set(close.loc[trade_start:].groupby(
            close.loc[trade_start:].index.to_period("M"))
            .apply(lambda g: g.index[0]))
        for n in TOPN_GRID:
            print(f"\n===== 回测 C熊市低波 | TOP_N={n}（全期一次，网格复用） =====")
            sel = make_selector_c(n, momL, mom20, vol20, regime_up, industry)
            nav, _, _ = ss.run_backtest(panels, rebal_dates, first_dates,
                                        selector=sel)
            raw_navs[n] = nav.loc[trade_start:]

    # --- 2. Walk-Forward 滚动向前验证（选股逐折as-of重跑） ---
    # 注意: 这里是WF的唯一计算处。结果 oos_ret/choices 直接供最终对比表/
    #       衰减检验/绘图使用，不再做第二次WF（严格模式的逐折结果不可被
    #       全量净值切片覆盖，否则STRICT_WF形同虚设）。
    mode = "严格as-of(选股/清洗逐折重建)" if STRICT_WF else "快速预计算(参数层滚动)"
    print(f"\n========== Walk-Forward (训练{TRAIN_YEARS}年→检验1年) | {mode} ==========")
    print(f"{'检验年':<8}{'选中TOP_N':>10}{'选中目标波动':>12}{'训练夏普':>10}{'检验夏普':>10}")
    oos_ret, choices = [], []
    vt_navs = None          # 最后一折(全量数据)的组合净值，供地形图/对照组复用
    for y in TEST_YEARS:
        tr_s, tr_e = f"{y-TRAIN_YEARS}-01-01", f"{y-1}-12-31"
        te_s, te_e = f"{y}-01-01", f"{y}-12-31"

        if STRICT_WF:
            # 站在检验年末重建一切: 数据/清洗/因子/选股/回测均as-of
            (panels, close, ret, first_dates,
             momL, mom20, vol20, regime_up) = build_fold_assets(universe, te_e)
            ts = close.index[close.index >= pd.Timestamp(TRADE_START)][0]
            rebal_dates = set(close.loc[ts:].groupby(
                close.loc[ts:].index.to_period("M"))
                .apply(lambda g: g.index[0]))
            fold_raw = {}
            for n in TOPN_GRID:
                sel = make_selector_c(n, momL, mom20, vol20, regime_up, industry)
                nav, _, _ = ss.run_backtest(panels, rebal_dates, first_dates,
                                            selector=sel)
                fold_raw[n] = nav.loc[ts:]
            fold_vt = {(n, tv): overlay_vt(fold_raw[n], tv)
                       for n in TOPN_GRID for tv in TVOL_GRID}
            print(f"[{y}] 折叠完成: 数据截至 {close.index[-1].date()}, "
                  f"{len(TOPN_GRID)} 个TOP_N回测完毕", flush=True)
        else:
            fold_vt = {(n, tv): overlay_vt(raw_navs[n], tv)
                       for n in TOPN_GRID for tv in TVOL_GRID}

        # 只在训练段内选参数（不许看检验段！）
        train_sharpes = {k: seg_sharpe(v, tr_s, tr_e)
                         for k, v in fold_vt.items()}
        key = max(train_sharpes, key=lambda k: np.nan_to_num(
            train_sharpes[k], nan=-99))
        test_sh = seg_sharpe(fold_vt[key], te_s, te_e)
        choices.append((y, key, train_sharpes[key], test_sh))
        oos_ret.append(seg_returns(fold_vt[key], te_s, te_e))
        print(f"{y:<8}{key[0]:>10}{key[1]:>12.2f}"
              f"{train_sharpes[key]:>10.2f}{test_sh:>10.2f}", flush=True)
        if y == TEST_YEARS[-1]:       # 最后一折=全量数据，复用作事后对照
            vt_navs = fold_vt
            trade_start = (list(fold_raw.values())[0].index[0] if STRICT_WF
                           else raw_navs[TOPN_GRID[0]].index[0])
            # 严格模式下最后一折的close就是全期面板(截至最新数据)，无需重建
    # 此时最后一折已回测到最新交易日, close.index 即全量面板日期轴

    # --- 3. 工具1: 参数敏感性地形图（全样本夏普网格，事后诊断用） ---
    grid = pd.DataFrame(index=TOPN_GRID, columns=TVOL_GRID, dtype=float)
    for n in TOPN_GRID:
        for tv in TVOL_GRID:
            p = ss.perf_stats(vt_navs[(n, tv)].loc[trade_start:])
            grid.loc[n, tv] = p["sharpe"]
    best_key = grid.stack().idxmax()
    print("\n========== 工具1: 参数敏感性地形图（全样本夏普） ==========")
    print(grid.round(2).to_string())
    print(f"事后最优(含检验段, 夸大参照): TOP_N={best_key[0]}, "
          f"TARGET_VOL={best_key[1]:.2f} 夏普={grid.stack().max():.2f}")
    # 高原/孤峰判断: 最优格与邻居的落差
    g = grid.values
    i0, j0 = TOPN_GRID.index(best_key[0]), TVOL_GRID.index(best_key[1])
    neigh = [g[i, j] for i in (i0-1, i0, i0+1) for j in (j0-1, j0, j0+1)
             if 0 <= i < len(TOPN_GRID) and 0 <= j < len(TVOL_GRID)
             and (i, j) != (i0, j0)]
    print(f"最优格邻居夏普均值={np.mean(neigh):.2f}, "
          f"落差={grid.stack().max()-np.mean(neigh):.2f} "
          f"({'孤峰警告: 最优解可能是噪声' if grid.stack().max()-np.mean(neigh) > 0.15 else '高原形态: 参数稳健'})")

    # --- 4. 汇总: 复用第2段的逐折WF结果, 不再重复计算 ---
    print(f"\n========== 工具2: Walk-Forward 汇总 | {mode} ==========")
    oos_nav = (1 + pd.concat(oos_ret)).cumprod()
    wp = ss.perf_stats(oos_nav)

    # 对照组: 事后最优(全量净值,含检验段) / 固定参数基线 / 沪深300
    oracle_nav = vt_navs[best_key].loc[trade_start:]
    op = ss.perf_stats(oracle_nav)
    base_nav = vt_navs[BASELINE_KEY].loc[trade_start:]
    bp = ss.perf_stats(base_nav)
    bench = bench_idx.reindex(close.index).ffill().loc[trade_start:]
    hp = ss.perf_stats(bench)

    print("\n========== 回测 vs 实盘能力: 最终对比 ==========")
    print(f"{'方案':<22}{'总收益':>10}{'年化':>9}{'波动':>9}"
          f"{'夏普':>7}{'最大回撤':>10}")
    for name, p in [("事后最优(全样本挑参)", op),
                    ("固定参数基线(10,0.25)", bp),
                    ("Walk-Forward样本外", wp),
                    ("沪深300", hp)]:
        print(f"{name:<22}{p['total']:>10.1%}{p['cagr']:>9.1%}{p['vol']:>9.1%}"
              f"{p['sharpe']:>7.2f}{p['mdd']:>10.1%}")
    print("=" * 75)
    degrade = wp["sharpe"] - np.mean([c[2] for c in choices if not np.isnan(c[2])])
    print(f"衰减检验: WF样本外夏普 {wp['sharpe']:.2f} vs 训练期平均夏普 "
          f"{np.mean([c[2] for c in choices if not np.isnan(c[2])]):.2f} "
          f"(差 {degrade:+.2f}, 负值=训练到实盘存在衰减)")

    # --- 5. 绘图: 地形图 + 样本外净值 ---
    fig, axes = plt.subplots(2, 1, figsize=(12, 10),
                             gridspec_kw={"height_ratios": [1, 1.5]})
    ax = axes[0]
    im = ax.imshow(grid.values.astype(float), cmap="RdYlGn", aspect="auto")
    for i in range(len(TOPN_GRID)):
        for j in range(len(TVOL_GRID)):
            ax.text(j, i, f"{grid.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(TVOL_GRID)))
    ax.set_xticklabels([f"{tv:.2f}" for tv in TVOL_GRID])
    ax.set_yticks(range(len(TOPN_GRID)))
    ax.set_yticklabels([f"N={n}" for n in TOPN_GRID])
    ax.set_xlabel("TARGET_VOL")
    ax.set_ylabel("TOP_N")
    ax.set_title("工具1: 参数敏感性地形图（全样本夏普｜高原=稳健 孤峰=过拟合）")
    # 标注: 事后最优(红星) + 每年WF选择(蓝圈)
    ax.plot(TVOL_GRID.index(best_key[1]), TOPN_GRID.index(best_key[0]),
            "r*", markersize=16, label="全样本事后最优")
    for y, key, _, _ in choices:
        ax.plot(TVOL_GRID.index(key[1]), TOPN_GRID.index(key[0]),
                "o", mec="blue", mfc="none", markersize=7, mew=1.2)
    ax.plot([], [], "o", mec="blue", mfc="none", label=f"WF各年选择({mode[:2]})")
    ax.legend(fontsize=9, loc="upper right")
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax2 = axes[1]
    ax2.plot(oos_nav.index, oos_nav.values, color="#E53935", linewidth=1.8,
             label=f"Walk-Forward样本外(诚实|{mode[:2]})")
    ax2.plot(oracle_nav.index, oracle_nav.values, color="#FB8C00",
             linewidth=1.2, label="事后最优(夸大)")
    ax2.plot(base_nav.index, base_nav.values, color="#43A047",
             linewidth=1.2, label="固定参数基线")
    ax2.plot(bench.index, bench.values, color="gray", linewidth=1.0,
             linestyle="--", label="沪深300")
    ax2.set_yscale("log")
    ax2.set_title("工具2: 样本外净值 vs 事后净值（对数轴）")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("lesson6_result.png", dpi=120)
    print("\n图表已保存: lesson6_result.png")


if __name__ == "__main__":
    main()
