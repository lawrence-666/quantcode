# -*- coding: utf-8 -*-
"""
第八课: 模拟盘与实盘监控 —— 把"策略失效"从感觉变成可判定的数字
====================================================
第七课思考题的结论落地:
  监控的对象不是收益, 是偏差; 判断的依据不是幅度, 是方向的持续性。
预期基准铁律: "预期"必须来自【当场重放】(信号日选股→按当时的价格推演),
  绝不能用历史回测曲线——否则幸存者偏差会被误记为执行误差。
五层归因模型(每月收益拆成五段):
  R_ideal  : 回测引擎复现(次日收盘成交+涨跌停顺延+费用, 来自lesson6严格折叠)
  R_exec   : 当场重放·实盘式执行(次日【开盘】成交, 100股取整, 涨停买不进, 费用)
  R_actual : 你的真实账户收益(手工录入 live_ledger.csv)
  落差分解:
    R_ideal - R_exec   = 执行假设代价(开盘vs收盘成交+取整现金, 工具2已量化)
    R_exec  - R_actual = 费用与成交落差(可从逐笔成交精确核算)
    R_actual的缺口中属于人为的部分 = manual_deviation列(没照做清单的部分, 自记)
    residual = actual - manual - ideal = 未解释残差(幸存者偏差/数据漂移/策略退化)
失效判定(对residual做单侧t检验):
  噪声是随机的会抵消, 失效是持续单向的。H0: mean(residual)>=0;
  t显著为负(12期以上, p<0.05) -> 结构性问题警报; 连续6月同向 -> 提前审查。
运行: python lesson8_monitor.py            # 历史回放演示(2017至今)
      每月把实际收益填入 live_ledger.csv 后再运行, 即输出实盘对账与判定
"""

import os

import numpy as np
import pandas as pd
from scipy import stats

import stock_selection as ss
from stock_pool import fetch_index_cons, filter_st, fetch_industry_map
from lesson5_risk import make_selector_c
from lesson6_validation import (build_fold_assets, seg_returns,
                                TRADE_START)
from lesson7_live import round_to_lot

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 可修改参数 ======================
DATA_START   = "20120101"
REPLAY_TOP_N = 10                 # 与第七课/第六课WF高频选择一致
REPLAY_START = 2017               # 回放起点(=WF检验段起点, 便于互相印证)
CAPITAL      = 5e5                # 回放用资金规模(取整误差随资金变小)
LEDGER_CSV   = "live_ledger.csv"  # 实盘对账账本(手工录入)
ALERT_STREAK = 6                  # 连续同向偏差审查线(月)
# ========================================================


def fold_rebal_schedule(close):
    """按月取调仓日(每月首个交易日)"""
    seg = close.loc[pd.Timestamp(TRADE_START):]
    return list(seg.groupby(seg.index.to_period("M")).apply(lambda g: g.index[0]))


def replay_execution(panels, close, ret, first_dates, momL, mom20, vol20,
                     regime_up, industry, signal_dt, exec_dt, exit_dt,
                     capital=CAPITAL):
    """当场重放·实盘式执行: 信号日收盘选股, exec_dt开盘成交, 持有到exit_dt开盘清仓。
    含: 涨停买不进(留现金)、100股取整、双边费用。返回(净收益, 落地率)。"""
    sel = make_selector_c(REPLAY_TOP_N, momL, mom20, vol20, regime_up, industry)
    picked = sel(close, ret, signal_dt, [], first_dates)
    if len(picked) == 0:
        return 0.0, 0.0
    w = ss.inv_vol_weights(list(picked.index), ret, signal_dt)
    px_buy = panels["open"].loc[exec_dt, w.index]
    prev_r = ret.loc[signal_dt, w.index]
    # 信号日涨停 -> 次日开盘大概率高开买不进(保守: 直接放弃该标的留现金)
    blocked = [s for s in w.index
               if not np.isnan(prev_r[s])
               and prev_r[s] >= ss.limit_pct(s, signal_dt) - 0.002]
    w = w.drop(blocked)
    if len(w) == 0:
        return 0.0, 0.0
    px_buy = px_buy.drop(blocked)
    tgt = w * capital
    shares = pd.Series({s: round_to_lot(tgt[s], px_buy[s]) for s in w.index})
    cost_buy = (shares * px_buy).sum()
    if cost_buy <= 0:
        return 0.0, 0.0
    nav_entry = (shares * px_buy).sum()
    # 持有期: 停牌ffill冻结, 末日开盘价结算
    held = close.loc[exec_dt:exit_dt, shares.index].ffill()
    px_sell = panels["open"].loc[exit_dt, shares.index]
    px_sell = px_sell.fillna(held.iloc[-1])          # 末日停牌按最后收盘价了结
    proceeds = (shares * px_sell).sum()
    fees = cost_buy * ss.BUY_COST + proceeds * ss.SELL_COST
    nav_ret = (proceeds - fees) / nav_entry - 1
    deploy = cost_buy / capital
    return nav_ret, deploy


def historical_replay(universe, industry):
    """逐月严格回放: 每个信号月用截至当月的数据重建管线(lesson6同款as-of)。"""
    years = list(range(REPLAY_START, pd.Timestamp.today().year + 1))
    rows = []
    fold_cache = {}
    for y in years:
        te_e = (f"{y}-12-31" if y < pd.Timestamp.today().year
                else pd.Timestamp.today().strftime("%Y-%m-%d"))
        if y not in fold_cache:
            print(f"[{y}] as-of重建管线(数据截至 {te_e})...", flush=True)
            fold_cache[y] = build_fold_assets(universe, te_e)
        (panels, close, ret, first_dates,
         momL, mom20, vol20, regime_up) = fold_cache[y]
        ts = close.index[close.index >= pd.Timestamp(TRADE_START)][0]
        rebals = fold_rebal_schedule(close)

        # R_ideal: 回测引擎复现(该年折叠内逐月收益)
        sel = make_selector_c(REPLAY_TOP_N, momL, mom20, vol20, regime_up, industry)
        nav, _, _ = ss.run_backtest(panels, set(rebals), first_dates, selector=sel)
        nav = nav.loc[ts:]

        months = [d for d in rebals if d.year == y]
        for i, dt in enumerate(months):
            nxt = rebals[rebals.index(dt) + 1] if rebals.index(dt) + 1 < len(rebals) \
                else close.index[-1]
            exec_dt = close.index[close.index.get_loc(dt) + 1] \
                if close.index.get_loc(dt) + 1 < len(close) else None
            r_ideal = seg_returns(nav, dt, nxt)
            r_ideal = float((1 + r_ideal).prod() - 1) if len(r_ideal) else 0.0
            if exec_dt is None or exec_dt > nxt:
                continue
            r_exec, deploy = replay_execution(
                panels, close, ret, first_dates, momL, mom20, vol20,
                regime_up, industry, dt, exec_dt, nxt)
            rows.append(dict(signal_month=dt.strftime("%Y-%m"),
                             regime="牛" if regime_up.loc[dt] else "熊",
                             r_ideal=r_ideal, r_exec=r_exec,
                             exec_gap=r_ideal - r_exec, deploy=deploy))
        print(f"[{y}] 回放 {len(months)} 个月完毕", flush=True)
    return pd.DataFrame(rows)


def ensure_ledger_template():
    """实盘账本模板: 每月收盘后手工追加一行"""
    if os.path.exists(LEDGER_CSV):
        return pd.read_csv(LEDGER_CSV)
    cols = ["signal_month",   # 信号月(与回放表同键, 如 2026-09)
            "r_actual",       # 账户当月真实收益率(小数, 如 0.0231)
            "manual_deviation",  # 人为偏离估计: 未照清单执行的金额占比×当月该股收益差,
                                 # 没干预填 0
            "note"]           # 备注(漏单/改单原因)
    pd.DataFrame(columns=cols).to_csv(LEDGER_CSV, index=False, encoding="utf-8-sig")
    print(f"已创建账本模板 {LEDGER_CSV}, 每月填入 r_actual 后再运行本课对账")
    return None


def failure_test(residual: pd.Series) -> dict:
    """单侧t检验: H0 = mean(residual) >= 0。t显著为负 = 结构性负偏警报。"""
    x = residual.dropna()
    out = dict(n=len(x), mean=float(x.mean()) if len(x) else np.nan,
               t=np.nan, p=np.nan, streak=0, streak_dir="")
    if len(x) < 3:
        return out
    tstat, p_two = stats.ttest_1samp(x, 0.0)
    out["t"] = float(tstat)
    out["p"] = float(p_two / 2) if tstat < 0 else float(1 - p_two / 2)
    s, d = 0, 0
    for v in x.iloc[::-1]:                       # 从最近月份回数的同向连续长度
        cur = 1 if v > 0 else -1
        if d == 0:
            d = cur
        if cur != d:
            break
        s += 1
    out["streak"], out["streak_dir"] = s, ("正" if d > 0 else "负")
    return out


def main():
    cons, _ = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    industry = fetch_industry_map()

    # --- 1. 历史回放演示: R_ideal vs R_exec 的结构性落差 ---
    print(f"\n========== 工具1: 历史当场重放({REPLAY_START}至今, 严格as-of) ==========")
    hist = historical_replay(universe, industry)
    n = len(hist)
    print(f"\n共 {n} 个月 | 平均落地率 {hist['deploy'].mean():.1%}")
    print(f"R_ideal(回测引擎) 月均 {hist['r_ideal'].mean():+.2%} | "
          f"R_exec(开盘成交) 月均 {hist['r_exec'].mean():+.2%}")
    gap = hist["exec_gap"]
    print(f"执行假设代价 R_ideal-R_exec: 月均 {gap.mean():+.2%}, "
          f"标准差 {gap.std():.2%}")
    print(f"  -> 这就是'次日收盘成交'假设每月的真实价签: "
          f"约 {abs(gap.mean()):.2%}/月, 年化约 {abs(gap.mean())*12:.1%}")
    print(f"  -> 落差标准差 {gap.std():.2%} >> 均值: 单月看是噪声, "
          f"只有长均值才有信息(呼应第七课思考题3)")

    # --- 2. 实盘账本与五层归因 ---
    ledger = ensure_ledger_template()
    merged = None
    if ledger is not None and len(ledger):
        ledger["signal_month"] = ledger["signal_month"].astype(str)
        hist["signal_month"] = hist["signal_month"].astype(str)
        merged = hist.merge(ledger, on="signal_month", how="inner")
        merged["r_actual"] = merged["r_actual"].astype(float)
        merged["manual_deviation"] = merged["manual_deviation"].fillna(0.0)
        merged["residual"] = (merged["r_actual"] - merged["manual_deviation"]
                              - merged["r_ideal"])
        print(f"\n========== 工具2: 实盘对账({len(merged)} 个月有记录) ==========")
        print(f"{'月份':<9}{'行情':>3}{'R_ideal':>9}{'R_exec':>9}"
              f"{'R_actual':>10}{'人为':>8}{'残差':>8}")
        for _, r in merged.iterrows():
            print(f"{r['signal_month']:<9}{r['regime']:>3}"
                  f"{r['r_ideal']:>9.2%}{r['r_exec']:>9.2%}"
                  f"{r['r_actual']:>10.2%}{r['manual_deviation']:>8.2%}"
                  f"{r['residual']:>8.2%}")
        ft = failure_test(merged["residual"])
        print("\n========== 工具3: 失效判定(残差单侧t检验) ==========")
        print(f"样本 {ft['n']} 月 | 残差均值 {ft['mean']:+.2%}/月 "
              f"| t={ft['t']:.2f}, 单侧p={ft['p']:.3f}")
        print(f"最近连续 {ft['streak']} 个月{ft['streak_dir']}偏")
        if ft["n"] >= 12 and ft["p"] < 0.05 and ft["t"] < 0:
            verdict = "结构性负偏警报: 停下排查(幸存者偏差?数据源漂移?策略退化?)"
        elif ft["streak"] >= ALERT_STREAK and ft["streak_dir"] == "负":
            verdict = f"连续{ALERT_STREAK}月负偏: 未达统计显著, 但触发提前审查"
        elif ft["n"] < 12:
            verdict = f"样本不足({ft['n']}/12月): 继续记账, 暂不判定"
        else:
            verdict = "残差无显著负偏: 策略按预期运转"
        print(f"判定: {verdict}")

    # --- 3. 绘图 ---
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1]})
    ax = axes[0]
    x = np.arange(len(hist))
    ax.bar(x - 0.2, hist["r_ideal"] * 100, width=0.4, color="#43A047",
           label="R_ideal 回测引擎复现")
    ax.bar(x + 0.2, hist["r_exec"] * 100, width=0.4, color="#FB8C00",
           label="R_exec 开盘成交重放")
    if merged is not None and len(merged):
        xm = [list(hist["signal_month"]).index(m) for m in merged["signal_month"]
              if m in set(hist["signal_month"])]
        ax.scatter(xm, merged["r_actual"] * 100, color="#E53935", zorder=5,
                   s=28, label="R_actual 实盘(录入)")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("月度收益(%)")
    ax.set_title("第八课: 当场重放基准 vs 回测引擎 vs 实盘")
    ax.legend(fontsize=9)
    step = max(1, len(hist) // 12)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(hist["signal_month"][::step], rotation=45, fontsize=8)

    ax2 = axes[1]
    cum_gap = hist["exec_gap"].cumsum() * 100
    ax2.plot(x, cum_gap, color="#FB8C00", linewidth=1.4,
             label="执行假设代价累计(R_ideal-R_exec)")
    if merged is not None and len(merged):
        cum_res = merged["residual"].cumsum() * 100
        ax2.plot(xm, cum_res, color="#E53935", linewidth=1.6, marker="o",
                 markersize=3, label="实盘残差累计(actual-manual-ideal)")
    ax2.axhline(0, color="gray", linewidth=0.8)
    ax2.set_ylabel("累计偏差(%)")
    ax2.set_title("偏差的累积路径: 随机噪声贴零轴走, 结构性问题持续偏离")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("lesson8_result.png", dpi=120)
    print("\n图表已保存: lesson8_result.png")


if __name__ == "__main__":
    main()
