# -*- coding: utf-8 -*-
"""
第四课前奏: 行情状态(Regime)实证检验
====================================================
检验猜想: "动量是进攻因子, 低波是防守因子"
方法: 沪深300指数 在200日均线上方=牛市状态 / 下方=熊市状态,
      分别统计两种行情下:
        - 动量多空价差 (Q5-Q1, 月均)
        - 低波溢价     (Q1-Q5, 月均, Q1=最低波动组)
防未来函数: 状态用信号日 t 的收盘与 MA200 判定, 收益取 t->下一调仓日

运行: .venv\\Scripts\\python.exe -X utf8 lesson4_regime_probe.py
"""

import os

import akshare as ak
import numpy as np
import pandas as pd

import stock_selection as ss
from stock_pool import fetch_index_cons, filter_st

MA_WIN = 200                 # 行情状态均线(经典趋势开关)
TEST_START = "20230101"
END_DATE   = "20251231"
MIN_STOCKS = 30
MIN_HISTORY_DAYS = 365


def fetch_index_close() -> pd.Series:
    """沪深300指数日线收盘(新浪源, 备用东财), 带缓存。"""
    path = os.path.join(ss.CACHE_DIR, "index_sh000300.csv")
    if os.path.exists(path):
        s = pd.read_csv(path, index_col=0, parse_dates=True)["close"]
        if s.index[-1] >= pd.Timestamp(END_DATE):
            return s
    try:
        df = ak.stock_zh_index_daily(symbol="sh000300")     # 新浪源, 全历史
    except Exception:
        df = ak.index_zh_a_hist(symbol="000300", period="daily",
                                start_date="20210101", end_date=END_DATE)
        df = df.rename(columns={"日期": "date", "收盘": "close"})
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["close"].astype(float)
    os.makedirs(ss.CACHE_DIR, exist_ok=True)
    s.to_csv(path)
    return s


def main():
    # --- 指数行情状态 ---
    idx = fetch_index_close()
    ma = idx.rolling(MA_WIN).mean()
    print(f"指数数据: {idx.index[0].date()} ~ {idx.index[-1].date()}")

    # --- 个股面板(复用缓存) ---
    cons, _ = fetch_index_cons("000300")
    cons, _ = filter_st(cons)
    universe = dict(zip(cons["code"], cons["name"]))
    panels = ss.build_panels(universe, "20220101", END_DATE)
    close, volume = panels["close"], panels["volume"]
    ret = close.pct_change()
    first_dates = close.apply(lambda s: s.first_valid_index())

    mom = close / close.shift(20) - 1            # 动量因子
    vol = ret.rolling(20).std()                  # 波动率因子

    rebal = sorted(close.groupby(close.index.to_period("M"))
                   .apply(lambda g: g.index[0]))
    rebal = [d for d in rebal if d >= pd.Timestamp(TEST_START)]
    pairs = [(rebal[i], rebal[i + 1]) for i in range(len(rebal) - 1)]

    idx_ma = pd.DataFrame({"c": idx, "ma": ma}).reindex(close.index).ffill()
    close_f = close.ffill()

    stats = {"up": {"mom": [], "vol": [], "mkt": []},
             "down": {"mom": [], "vol": [], "mkt": []}}

    for t, t_next in pairs:
        # 行情状态: 信号日 t 的收盘 vs 200日均线(t 日已知, 无未来函数)
        regime = "up" if idx_ma.loc[t, "c"] > idx_ma.loc[t, "ma"] else "down"
        fwd = close_f.loc[t_next] / close_f.loc[t] - 1

        valid = close.loc[t].notna() & fwd.notna()
        for sym in valid[valid].index:
            fd = first_dates[sym] if sym in first_dates.index else pd.NaT
            if pd.isna(fd) or (t - fd).days < MIN_HISTORY_DAYS:
                valid[sym] = False
        if valid.sum() < MIN_STOCKS:
            continue
        rv = fwd[valid]

        g_mom = pd.qcut(mom.loc[t][valid].rank(method="first"), 5, labels=False)
        g_vol = pd.qcut(vol.loc[t][valid].rank(method="first"), 5, labels=False)
        stats[regime]["mom"].append(rv[g_mom == 4].mean() - rv[g_mom == 0].mean())
        stats[regime]["vol"].append(rv[g_vol == 0].mean() - rv[g_vol == 4].mean())
        stats[regime]["mkt"].append(rv.mean())

    # --- 输出 ---
    idx_ret = (idx_ma["c"] / idx_ma["c"].shift(1) - 1).reindex(close.index)
    print(f"\n{'='*56}")
    for regime, name in [("up", "牛市状态(指数>200日均线)"),
                         ("down", "熊市状态(指数<200日均线)")]:
        d = stats[regime]
        n = len(d["mom"])
        if n == 0:
            print(f"{name}: 无样本期")
            continue
        mom_sp = np.mean(d["mom"])
        vol_pm = np.mean(d["vol"])
        mkt = np.mean(d["mkt"])
        print(f"{name}  共 {n} 期")
        print(f"  动量价差(Q5-Q1): {mom_sp:+.2%} /月  "
              f"{'← 进攻有效' if mom_sp > 0 else '← 进攻失效'}")
        print(f"  低波溢价(Q1-Q5): {vol_pm:+.2%} /月  "
              f"{'← 防守有效' if vol_pm > 0 else '← 防守失效'}")
        print(f"  全池等权月均  : {mkt:+.2%}")
    print("=" * 56)
    print("注: 月均收益×12 可粗年化; 样本量有限, 结论需样本外复核")


if __name__ == "__main__":
    main()
