# -*- coding: utf-8 -*-
"""
第二课: 沪深300 动态股票池 + 因子轮动（完整选股流程）
====================================================
优化改动：数据提前预热一年，获取真实上市日期，严谨新股过滤，消除近似幸存者偏差
流程: 指数成分股 -> ST剔除 -> 数据下载(OHLC前复权) -> 新股时点剔除【严谨版】
      -> 动量+低波打分 -> 逆波动率加权 -> 月度调仓
      (交易规则沿用第一课固定标准: 滑点/涨跌停/吊灯止损/冷静期)

股票池替换: 修改 INDEX_CODE（如 "000905" 中证500）
调仓/因子/持仓数: 在 stock_selection.py 顶部统一配置

运行: .venv\\Scripts\\python.exe -X utf8 lesson2_selection.py
      （首次运行需下载约 300 只股票数据，约 5~10 分钟；之后走缓存）
"""

import pandas as pd

import stock_selection as ss
from stock_pool import (fetch_index_cons, filter_new_in_period, filter_st)

INDEX_CODE = "000300"        # 股票池来源指数: 沪深300
DATA_FETCH_START = "20220101" # 行情提前拉1年，用于获取真实上市首日、因子预热
START_DATE = "20230101"       # 策略正式开始交易、净值计算起点
END_DATE   = "20251231"


def main():
    # --- 1. 股票池构建: 指数成分股 -> ST 剔除 ---
    cons, source = fetch_index_cons(INDEX_CODE)
    print(f"成分股来源: {source} | {INDEX_CODE} 成分股 {len(cons)} 只")
    cons, n_st = filter_st(cons)
    print(f"剔除 ST/退市风险股: {n_st} 只 -> 候选池 {len(cons)} 只\n")

    universe = dict(zip(cons["code"], cons["name"]))

    # --- 2. 数据面板（复用第一课: 双源容错 + 本地缓存 + 前复权）---
    # 使用 DATA_FETCH_START 拉取更长区间数据
    panels = ss.build_panels(universe, DATA_FETCH_START, END_DATE)
    close = panels["close"]
    print(f"\n完整数据面板: {close.shape[0]} 个交易日 × {close.shape[1]} 只股票")
    print(f"数据区间：{close.index[0].date()} ~ {close.index[-1].date()}")

    # --- 3. 获取每只股票【真实上市首日】（依靠前置一年数据，不再近似估算）---
    first_dates = close.apply(lambda s: s.first_valid_index())
    n_total_new = sum(first_dates >= pd.Timestamp(START_DATE))
    print(f"回测交易起点后才上市标的数量: {n_total_new} 只，将在选股时点动态过滤")

    # --- 4. 截取【正式交易区间】，生成调仓日期集合 ---
    trade_start_dt = pd.Timestamp(START_DATE)
    close_trade_window = close.loc[trade_start_dt:].copy()
    rebal_dates = set(close_trade_window.groupby(close_trade_window.index.to_period(ss.REBAL_FREQ))
                      .apply(lambda g: g.index[0]))

    # 传入first_dates，回测内部在每个调仓选股时校验上市时长
    nav, rebal_log, stop_log = ss.run_backtest(panels, rebal_dates,
                                               first_dates=first_dates)
    # 净值只保留正式交易区间: 预热期空仓不计入绩效（否则年化年数被摊长）
    nav = nav.loc[trade_start_dt:]

    # --- 5. 基准: 候选池等权买入持有（同样限制正式交易区间）---
    bench_panel = close.loc[trade_start_dt:]
    bench_ret = bench_panel.ffill().pct_change().fillna(0.0).mean(axis=1)
    bench = (1 + bench_ret).cumprod()
    bench = bench / bench.iloc[0]

    # --- 6. 输出 ---
    name = lambda s: universe.get(s, s)
    print("\n========== 调仓记录（前 5 期） ==========")
    for date, hold, blk_b, blk_s in rebal_log[:5]:
        extra = ""
        if blk_b:
            extra += f" [涨停未买入:{','.join(name(s) for s in blk_b)}]"
        if blk_s:
            extra += f" [跌停未卖出:{','.join(name(s) for s in blk_s)}]"
        print(f"{date.date()} -> {' '.join(name(s) for s in hold)}{extra}")
    print(f"... 共 {len(rebal_log)} 期")
    print(f"持仓期止损触发: {len(stop_log)} 次")

    s, b = ss.perf_stats(nav), ss.perf_stats(bench)
    print("\n========== 回测结果对比（沪深300候选池） ==========")
    print(f"{'指标':<10}{'策略(轮动)':>14}{'基准(等权持有)':>14}")
    print(f"{'总收益率':<10}{s['total']:>14.2%}{b['total']:>14.2%}")
    print(f"{'年化收益':<10}{s['cagr']:>14.2%}{b['cagr']:>14.2%}")
    print(f"{'年化波动':<10}{s['vol']:>14.2%}{b['vol']:>14.2%}")
    print(f"{'夏普比率':<10}{s['sharpe']:>14.2f}{b['sharpe']:>14.2f}")
    print(f"{'最大回撤':<10}{s['mdd']:>14.2%}{b['mdd']:>14.2%}")
    print("===================================================")

    out = pd.DataFrame({"strategy": nav, "benchmark": bench})
    out.to_csv("lesson2_result.csv")
    print("\n净值曲线已保存: lesson2_result.csv")
    print("【重要提示】已使用前置一年行情识别真实上市日期，新股过滤更加严谨")


if __name__ == "__main__":
    main()