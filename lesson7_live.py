# -*- coding: utf-8 -*-
"""
第七课: 实盘化专题 —— 把通过验证的策略改造成可执行的信号系统
====================================================
第六课结论: 严格WF样本外夏普1.06无衰减，策略机制可信。
本课回答三个实盘问题（第六课思考题）:
  工具1 调仓清单生成器: 每月收盘后跑一次，输出"明天照着下单"的清单。
      A股规则: 买入最小单位100股(1手)、卖出可零股；清单给出整数手股数、
      金额、预估费用、涨跌停参考价与停牌提示。
  工具2 执行偏差审计:
      a) 资金规模实验: 100股取整后，不同资金量的落地率/残余现金/权重偏差
      b) 隔夜跳空统计: 回测假设"次日收盘成交"，实盘只能在次日盘中成交，
         隔夜跳空就是这份假设的量化代价
  工具3 幸存者偏差算账: 免费源拿不到历史成分股，用结构计数(调仓事件×
      剔除上限) + 退市股实拉 给出偏差的量级与方向，最后给WF成绩打折
底座: C熊市低波(龙头池+MA200状态切换) TOP_N=10 + EWMA波动率目标化
      (第六课严格WF验证通过的配置)
"""

import os

import numpy as np
import pandas as pd

import stock_selection as ss
from stock_pool import fetch_index_cons, filter_st, fetch_industry_map
from lesson5_risk import make_selector_c
from lesson6_validation import (build_fold_assets,
                                POS_VOL_SPAN, MIN_POS, MAX_POS, TRADE_START)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 可修改参数 ======================
DATA_START   = "20120101"
LIVE_TOP_N   = 10            # 第六课WF多次选中的持仓数
LIVE_TGT_VOL = 0.30          # 地形图事后最优格(高原上任何格子差异<0.02)
CAPITAL_LEVELS = [1e5, 3e5, 5e5, 1e6]    # 资金规模实验
HOLDINGS_CSV = "holdings.csv"            # 现有持仓(可选): 列 code,shares
GAP_YEARS    = 3             # 隔夜跳空统计的回看年数
LOT          = 100           # A股一手=100股
# ========================================================


def live_targets(panels, close, ret, first_dates, momL, mom20, vol20,
                 regime_up, industry):
    """截至最新收盘日的目标权重 = 逆波动率股内权重 × VT仓位乘数。

    VT乘数: 用策略近段已实现波动率现场计算(与回测overlay同公式，
    不取shift后的滞后值——实盘要的是"今天生效"的仓位)。
    """
    sel = make_selector_c(LIVE_TOP_N, momL, mom20, vol20, regime_up, industry)
    date = close.index[-1]
    picked = sel(close, ret, date, [], first_dates)
    if len(picked) == 0:
        raise RuntimeError("选股器返回空(防守空仓): 最新数据日不可交易标的过多")
    stock_w = ss.inv_vol_weights(list(picked.index), ret, date)

    # 回测一次取净值 -> 现场复算VT仓位(与回测overlay同公式，取当日生效值)
    trade_start = close.index[close.index >= pd.Timestamp(TRADE_START)][0]
    rebal_dates = set(close.loc[trade_start:].groupby(
        close.loc[trade_start:].index.to_period("M"))
        .apply(lambda g: g.index[0]))
    nav, _, _ = ss.run_backtest(panels, rebal_dates, first_dates, selector=sel)
    r = nav.loc[trade_start:].pct_change().fillna(0.0)
    real_vol = r.ewm(span=POS_VOL_SPAN).std().iloc[-1] * np.sqrt(252)
    pos = float(np.clip(LIVE_TGT_VOL / real_vol, MIN_POS, MAX_POS))
    return stock_w, pos, real_vol, nav


def round_to_lot(amount: float, price: float) -> int:
    """金额 -> 可成交股数(向下取整到手)"""
    if price <= 0 or np.isnan(price):
        return 0
    return int(amount / price // LOT * LOT)


def order_sheet(stock_w, pos, capital, holdings, universe, industry,
                close, ret):
    """生成调仓清单。holdings: {code: shares}，空=新建仓。"""
    date = close.index[-1]
    rows = []
    for sym, w in (stock_w * pos).sort_values(ascending=False).items():
        px = close.loc[date, sym]
        prev_r = ret.loc[date, sym]
        lp = ss.limit_pct(sym, date)
        target_amt = capital * w
        tgt_shares = round_to_lot(target_amt, px)
        cur = holdings.get(sym, 0)
        delta = tgt_shares - cur
        direction = "买入" if delta > 0 else ("卖出" if delta < 0 else "持有")
        cost = abs(delta) * px * (ss.BUY_COST if delta > 0 else ss.SELL_COST)
        stat = ""
        if np.isnan(close.loc[date, sym]) or np.isnan(px):
            stat = "停牌!"
        elif not np.isnan(prev_r) and prev_r >= lp - 0.002 and delta > 0:
            stat = "今日涨停,明日或买不进"
        elif not np.isnan(prev_r) and prev_r <= -lp + 0.002 and delta < 0:
            stat = "今日跌停,明日或卖不出"
        rows.append(dict(code=sym, name=universe.get(sym, sym),
                         industry=industry.get(sym, ""),
                         target_w=w, px=px, tgt_shares=tgt_shares,
                         cur_shares=cur, direction=direction,
                         delta=delta, amt=delta * px, cost=cost,
                         up_px=px * (1 + lp), dn_px=px * (1 - lp),
                         note=stat))
    return pd.DataFrame(rows)


def capital_experiment(stock_w, pos, close, universe):
    """不同资金规模下100股取整的执行偏差"""
    px = close.loc[close.index[-1], stock_w.index]
    rows = []
    for cap in CAPITAL_LEVELS:
        tgt = stock_w * pos * cap
        shares = {s: round_to_lot(tgt[s], px[s]) for s in stock_w.index}
        invested = sum(shares[s] * px[s] for s in shares)
        w_real = pd.Series({s: shares[s] * px[s] / cap for s in shares})
        w_ideal = stock_w * pos
        dev = (w_real.sub(w_ideal, fill_value=0.0)).abs()
        rows.append((cap, invested / cap, 1 - invested / cap,
                     dev.mean(), dev.max(),
                     int((pd.Series(shares) == 0).sum())))
    return pd.DataFrame(rows, columns=["capital", "deploy", "idle",
                                       "avg_dev", "max_dev", "n_missed"])


def overnight_gaps(panels):
    """全池隔夜跳空统计(近GAP_YEARS年): |开盘/昨收-1| 的分布。
    回测假设次日收盘成交(跳空风险为零)，实盘无法做到——这是二者的
    一项结构性差异，用历史分布给出量级。"""
    o, c = panels["open"], panels["close"]
    gap = (o / c.ffill().shift(1) - 1).abs()          # 面板: 日期×股票
    cutoff = pd.Timestamp.today() - pd.DateOffset(years=GAP_YEARS)
    vals = gap.loc[gap.index >= cutoff].values.ravel()
    return pd.Series(vals[~np.isnan(vals)])


def survivor_bill():
    """幸存者偏差结构账: 历史成分缺席数 + 退市股实拉验证"""
    years = (pd.Timestamp.today() - pd.Timestamp("2013-01-01")).days / 365.25
    events = int(years * 2)                       # 沪深300每年6/12月两次调整
    cap_per_event = int(0.10 * 300)               # 规则上限: 单次调整≤10%
    lo, hi = int(events * cap_per_event * 0.4), events * cap_per_event
    bill = dict(years=years, events=events, cap_per_event=cap_per_event,
                lo=lo, hi=hi)
    # 退市股实拉(沪/深交易所名单): 免费源能拿到的最直接"死者名单"
    import akshare as ak
    dl = {}
    for exch, func in (("沪", ak.stock_info_sh_delist),
                       ("深", ak.stock_info_sz_delist)):
        try:
            df = func()
            dl[exch] = df
        except Exception as e:
            print(f"  [退市名单] {exch}交所拉取失败: {type(e).__name__}: {e}")
    bill["delist_tables"] = dl
    return bill


def main():
    # --- 0. 股票池与行业映射 ---
    cons, source = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    industry = fetch_industry_map()

    # --- 1. as-of最新数据重建管线(第六课严格模式同款) ---
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    (panels, close, ret, first_dates,
     momL, mom20, vol20, regime_up) = build_fold_assets(universe, today)
    date = close.index[-1]
    print(f"\n面板截至 {date.date()} | {close.shape[1]} 只 | "
          f"行情状态: {'牛市(动量进攻)' if regime_up.iloc[-1] else '熊市(低波防守)'}")

    # --- 2. 工具1: 调仓清单 ---
    stock_w, pos, real_vol, nav = live_targets(
        panels, close, ret, first_dates, momL, mom20, vol20, regime_up,
        industry)
    print(f"\n========== 工具1: 调仓清单(信号日 {date.date()}) ==========")
    print(f"组合近{POS_VOL_SPAN}日EWMA已实现波动={real_vol:.1%}, "
          f"目标{LIVE_TGT_VOL:.0%} -> VT仓位乘数={pos:.2f}")

    holdings = {}
    if os.path.exists(HOLDINGS_CSV):
        h = pd.read_csv(HOLDINGS_CSV, dtype={"code": str})
        holdings = dict(zip(h["code"], h["shares"]))
        print(f"已读取现有持仓 {HOLDINGS_CSV}: {len(holdings)} 只")
    else:
        print(f"(未找到 {HOLDINGS_CSV}, 按新建仓生成; 建好后放入该文件"
              f"(列: code,shares)即可生成增量买卖单)")

    cap = CAPITAL_LEVELS[2]     # 清单示例用50万
    sheet = order_sheet(stock_w, pos, cap, holdings, universe, industry,
                        close, ret)
    print(f"\n示例清单(资金 {cap/1e4:.0f} 万 | 一手={LOT}股):")
    print(f"{'代码':<8}{'名称':<8}{'行业':<6}{'目标权重':>7}{'参考价':>8}"
          f"{'目标股数':>8}{'方向':>5}{'数量':>7}{'金额':>10}")
    for _, r in sheet.iterrows():
        print(f"{r['code']:<8}{r['name']:<8}{r['industry'][:3]:<6}"
              f"{r['target_w']:>7.1%}{r['px']:>8.2f}{r['tgt_shares']:>8d}"
              f"{r['direction']:>5}{abs(r['delta']):>7d}{r['amt']:>10,.0f}"
              + (f"  {r['note']}" if r["note"] else ""))
    cash = cap - sheet["tgt_shares"].mul(sheet["px"]).sum()
    total_cost = sheet["cost"].sum()
    print(f"取整后残余现金: {cash:,.0f} ({cash/cap:.1%}) | "
          f"预估费用(含滑点): {total_cost:,.0f}")
    print(f"明日下单参考价区间: 各股±涨跌停价已列入CSV (lesson7_order_sheet.csv)")
    sheet.to_csv("lesson7_order_sheet.csv", index=False, encoding="utf-8-sig")

    # --- 3. 工具2a: 资金规模实验 ---
    ce = capital_experiment(stock_w, pos, close, universe)
    print("\n========== 工具2a: 100股取整的执行偏差(按资金规模) ==========")
    print(f"{'资金':>10}{'落地率':>9}{'残余现金':>9}{'平均权重偏差':>12}"
          f"{'最大权重偏差':>12}{'买不满一手':>10}")
    for _, r in ce.iterrows():
        print(f"{r['capital']/1e4:>9.0f}万{r['deploy']:>9.1%}{r['idle']:>9.1%}"
              f"{r['avg_dev']:>12.2%}{r['max_dev']:>12.2%}"
              f"{int(r['n_missed']):>10d}")

    # --- 4. 工具2b: 隔夜跳空统计 ---
    gap = overnight_gaps(panels)
    print(f"\n========== 工具2b: 隔夜跳空(近{GAP_YEARS}年, 全池"
          f"{len(gap)}个样本) ==========")
    print(f"|开盘/昨收-1|: 均值={gap.mean():.2%}, 中位数={gap.median():.2%}, "
          f"95分位={gap.quantile(0.95):.2%}, 99分位={gap.quantile(0.99):.2%}")
    print(f"跳空>1%的天数占比={(gap > 0.01).mean():.1%} —— "
          f"这是'次日收盘成交'假设无法覆盖的执行风险量级")

    # --- 5. 工具3: 幸存者偏差算账 ---
    bill = survivor_bill()
    print("\n========== 工具3: 幸存者偏差账本 ==========")
    print(f"2013年至今约 {bill['years']:.0f} 年, 沪深300定期调整 "
          f"{bill['events']} 次(每年6/12月)")
    print(f"单次调整上限 {bill['cap_per_event']} 只(10%规则) -> "
          f"缺席的历史成分股约 {bill['lo']}~{bill['hi']} 只")
    print(f"而我们的回测池 = 今日在任的 300 只: 只看到了活下来的那一半")
    for exch, df in bill["delist_tables"].items():
        if df is None:
            continue
        date_col = next((c for c in df.columns if "日期" in c or "date" in c.lower()), None)
        n_recent = len(df)
        if date_col is not None:
            d = pd.to_datetime(df[date_col], errors="coerce")
            n_recent = int((d >= "2013-01-01").sum())
        print(f"  {exch}交所 2013 年以来退市股: {n_recent} 只"
              f"(池内退市风险被系统性排除)")

    wf_cagr = 0.284            # 第六课严格WF样本外年化
    wf_sharpe = 1.06
    print("\n偏差方向与打折:")
    print("  方向: 被剔除的成分股多为市值萎缩/基本面走弱者(剔除按市值排名),")
    print("        选股策略系统性排除了'日后会变差'的股票 -> 回测收益虚高")
    print("  量级: A股指数化研究经验值约年化 1%~3%")
    print(f"  折后实盘预期: 年化 {wf_cagr:.1%} -> 约 "
          f"{wf_cagr-0.03:.1%}~{wf_cagr-0.01:.1%}, "
          f"夏普 {wf_sharpe:.2f} -> 约 {wf_sharpe*0.85:.2f}~{wf_sharpe*0.93:.2f}")

    # --- 6. 绘图: 资金规模落地率 + 跳空分布 + 目标持仓 ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    caps = ce["capital"] / 1e4
    ax.bar(caps, ce["deploy"] * 100, width=6, color="#43A047")
    ax.set_xlabel("资金规模(万)")
    ax.set_ylabel("落地率(%)")
    ax.set_ylim(80, 101)
    ax.set_title("工具2a: 100股取整后的资金落地率")
    for x, v in zip(caps, ce["deploy"] * 100):
        ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)

    ax = axes[1]
    ax.hist(gap.clip(upper=0.05) * 100, bins=50, color="#FB8C00", alpha=0.8)
    ax.axvline(gap.mean() * 100, color="#E53935", linestyle="--",
               label=f"均值 {gap.mean():.2%}")
    ax.set_xlabel("|隔夜跳空| (%)")
    ax.set_title(f"工具2b: 近{GAP_YEARS}年隔夜跳空分布(截尾5%)")
    ax.legend(fontsize=9)

    ax = axes[2]
    w_show = (stock_w * pos).sort_values()
    names = [f"{universe.get(s, s)}" for s in w_show.index]
    ax.barh(names, w_show.values * 100, color="#1E88E5")
    ax.set_xlabel("目标权重(%)")
    ax.set_title(f"下期目标持仓 | 仓位{pos:.0%} 现金{1-pos:.0%}")
    fig.tight_layout()
    fig.savefig("lesson7_result.png", dpi=120)
    print("\n图表已保存: lesson7_result.png | 清单: lesson7_order_sheet.csv")


if __name__ == "__main__":
    main()
