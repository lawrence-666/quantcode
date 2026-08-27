# -*- coding: utf-8 -*-
"""
双均线策略参数扫描（网格搜索）
====================================================
对快/慢均线周期组合逐一回测，输出收益对比并保存 CSV。

原理: cerebro.optstrategy() 会为每组参数创建独立的策略实例，
完整跑一遍回测；跑完后从每个实例的分析器中收集指标比较。

运行: .venv\\Scripts\\python.exe -X utf8 parameter_scan.py
"""

import backtrader as bt
import pandas as pd

from dual_ma_backtest import (
    INIT_CASH, SYMBOL, START_DATE, END_DATE,
    AShareCommInfo, DualMAStrategy, fetch_daily_data,
)

# ====================== 扫描范围（可修改） ======================
FAST_RANGE = range(5, 51, 5)      # 快均线: 5,10,15,...,50
SLOW_RANGE = range(20, 181, 20)   # 慢均线: 20,40,60,...,180
MAX_CPUS   = 1                    # 并行进程数。Windows 下建议先用 1
                                  # （multiprocessing 为 spawn 模式，进程多时
                                  #  启动开销大甚至卡顿），数据量大时可尝试调大
# ================================================================


class FinalValue(bt.Analyzer):
    """记录回测期末总资产的分析器，便于跨参数组合比较。"""

    def notify_cashvalue(self, cash, value):
        self._value = value

    def get_analysis(self):
        return {"final_value": getattr(self, "_value", None)}


def main():
    # 数据只取一次，所有参数组合共用同一份数据
    df = fetch_daily_data(SYMBOL, START_DATE, END_DATE)
    data = bt.feeds.PandasData(dataname=df)

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    # 注意: optstrategy 对多个可迭代参数做笛卡尔积；
    # 非法组合(fast >= slow)由策略 __init__ 抛出 bt.StrategySkipError 跳过
    cerebro.optstrategy(
        DualMAStrategy,
        fast=list(FAST_RANGE),
        slow=list(SLOW_RANGE),
        verbose=False,             # 标量参数 = 所有组合共用的固定值
    )
    cerebro.broker.setcash(INIT_CASH)
    cerebro.broker.addcommissioninfo(AShareCommInfo())
    cerebro.addanalyzer(FinalValue, _name="fv")

    n_combos = len(FAST_RANGE) * len(SLOW_RANGE)
    print(f"标的 {SYMBOL} | 共 {n_combos} 组参数，开始扫描...\n")
    runs = cerebro.run(maxcpus=MAX_CPUS)

    # 收集结果: optstrategy 返回嵌套列表，每个元素是一组参数对应的策略实例；
    # 被 StrategySkipError 跳过的非法组合为空列表，需过滤
    rows = []
    for run in runs:
        if not run:
            continue
        strat = run[0]
        fv = strat.analyzers.fv.get_analysis()["final_value"]
        rows.append({
            "fast": strat.params.fast,
            "slow": strat.params.slow,
            "final_value": round(fv, 2),
            "return_pct": round((fv / INIT_CASH - 1) * 100, 2),
        })

    result = (pd.DataFrame(rows)
              .sort_values("return_pct", ascending=False)
              .reset_index(drop=True))
    print(result.to_string())
    result.to_csv("scan_result.csv", index=False, encoding="utf-8-sig")
    print("\n结果已保存到 scan_result.csv")
    print("提醒: 收益最高 ≠ 最优参数。警惕过拟合——优先选择邻近参数"
          "表现也稳定的'平台区'，并用其他时间段/标的做样本外验证。")


if __name__ == "__main__":
    main()
