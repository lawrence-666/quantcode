# -*- coding: utf-8 -*-
"""
双均线交叉策略 —— 最小可运行的 Backtrader 回测示例
====================================================
数据源: AKShare（免费，A 股日线行情）
策略  : MA20 上穿 MA60（金叉）买入；MA20 下穿 MA60（死叉）清仓卖出

运行方式（在项目根目录，先激活虚拟环境或使用 .venv 中的 python）:
    .venv\\Scripts\\python.exe dual_ma_backtest.py
"""

import akshare as ak
import backtrader as bt
import pandas as pd

# ====================== 可修改参数 ======================
SYMBOL     = "600519"      # 标的代码（贵州茅台），可换成任意 A 股代码，如 "000001"、"510300"
START_DATE = "20230101"    # 数据起始日期，格式 YYYYMMDD
END_DATE   = "20251231"    # 数据结束日期，格式 YYYYMMDD
FAST_MA    = 20            # 短均线周期
SLOW_MA    = 60            # 长均线周期
INIT_CASH  = 1_000_000.0   # 初始资金（元）。注意: 一手=100股，茅台约1400元/股，
                           # 一手需约14万，初始资金不足一手会导致永远无法买入
COMMISSION   = 0.000235    # 佣金费率（万2.35），买卖双边收取
MIN_COMM     = 5.0         # 单笔佣金最低 5 元（不免5）
STAMP_DUTY   = 0.0005      # 印花税 0.05%，仅卖出收取
TRANSFER_FEE = 0.00001     # 过户费 0.001%，买卖双边收取
PLOT       = True          # 是否绘图（无图形界面时改为 False）
T1_RULE        = True      # A股T+1: 当日买入的股票，次一交易日才可卖出
                           # （资金为 T+0: 卖出所得当日即可再买入，无需冻结）
# --- 仓位管理 ---
RISK_PER_TRADE = 0.02      # 单笔交易风险占总资金比例(2%): 仓位由止损距离反推
ATR_PERIOD     = 14        # ATR 周期（衡量真实波动幅度）
ATR_STOP_MULT  = 3.0       # 止损距离 = ATR × 倍数（吊灯止损），并随价上移
TAKE_PROFIT    = 0.0       # 固定止盈比例，0=关闭（趋势策略建议用移动止损代替）
# ========================================================


def _prefix_symbol(symbol: str) -> str:
    """为代码加上市场前缀（腾讯源需要）: 6 开头为 sh，其余为 sz。"""
    return symbol if symbol[:2] in ("sh", "sz") else \
        ("sh" + symbol if symbol.startswith("6") else "sz" + symbol)


def _fetch_from_em(symbol: str, start: str, end: str) -> pd.DataFrame:
    """主数据源: 东方财富（AKShare stock_zh_a_hist），返回中文列名。"""
    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start,
        end_date=end,
        adjust="qfq",          # 前复权，保证均线/收益计算连续
    )
    if df is None or df.empty:
        raise RuntimeError("东财接口未返回数据")
    return df.rename(columns={
        "日期": "date", "开盘": "open", "最高": "high",
        "最低": "low", "收盘": "close", "成交量": "volume",
    })


def _fetch_from_tx(symbol: str, start: str, end: str) -> pd.DataFrame:
    """备用数据源: 腾讯（AKShare stock_zh_a_hist_tx），列名已是英文。"""
    df = ak.stock_zh_a_hist_tx(
        symbol=_prefix_symbol(symbol),   # 腾讯源需要 "sh600519"/"sz000001" 格式
        start_date=start,
        end_date=end,
        adjust="qfq",
    )
    if df is None or df.empty:
        raise RuntimeError("腾讯接口未返回数据")
    return df


def fetch_daily_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    """获取 A 股前复权日线数据并清洗为 Backtrader 所需格式。

    优先用东财接口；若被限流/网络失败，自动降级到腾讯接口。
    返回 DataFrame 要求: 索引为日期(DatetimeIndex)，
    包含 open / high / low / close / volume 列，按时间升序。
    """
    try:
        df = _fetch_from_em(symbol, start, end)
        print("数据源: 东方财富")
    except Exception as e:
        print(f"东财接口不可用({type(e).__name__})，切换到腾讯备用源...")
        df = _fetch_from_tx(symbol, start, end)
        print("数据源: 腾讯")

    # 数据清洗: 取必需列、转日期索引、去重、去缺失值、按时间升序
    df = df[["date", "open", "high", "low", "close", "volume"]]
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset="date").set_index("date").sort_index()
    df = df.dropna()
    df = df.astype(float)
    if df.empty:
        raise RuntimeError(f"清洗后无有效数据，请检查 {symbol} 与日期区间")
    return df


class AShareCommInfo(bt.CommInfoBase):
    """A 股真实费用模型。

    - 佣金: 万2.35，双边收取，单笔不足 5 元按 5 元计（不免5）
    - 印花税: 成交金额 0.05%，仅卖出收取
    - 过户费: 成交金额 0.001%，双边收取
    - 各项费用最小计量到分，四舍五入到 0.01 元
    """

    params = (
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
    )

    def _getcommission(self, size, price, pseudoexec):
        turnover = abs(size) * price                          # 成交金额
        comm = round(max(turnover * COMMISSION, MIN_COMM), 2)  # 佣金，最低5元
        comm += round(turnover * TRANSFER_FEE, 2)              # 过户费，双边
        if size < 0:                                           # 印花税，仅卖出
            comm += round(turnover * STAMP_DUTY, 2)
        return comm


class DualMAStrategy(bt.Strategy):
    """双均线交叉策略: 金叉买入，死叉/止损/止盈卖出。

    仓位管理: 固定风险仓位法(单笔风险=RISK_PER_TRADE) + ATR 吊灯移动止损；
    含 A 股 T+1 规则: 当日买入的股票次一交易日才可卖出；
    若卖出当日被 T+1 限制，则顺延到次日尽早卖出。
    """

    params = dict(fast=20, slow=60,   # 均线周期，可在 addstrategy 时覆盖
                  verbose=True)       # 是否打印交易明细（参数扫描时建议关闭）

    def __init__(self):
        if self.p.fast >= self.p.slow:
            # 非法参数组合(快线周期≥慢线)：跳过本次回测，供参数扫描使用
            raise bt.StrategySkipError
        fast_ma = bt.ind.SMA(period=self.p.fast)
        slow_ma = bt.ind.SMA(period=self.p.slow)
        # CrossOver: >0 表示快线上穿慢线(金叉)，<0 表示下穿(死叉)
        self.crossover = bt.ind.CrossOver(fast_ma, slow_ma)
        self.atr = bt.ind.ATR(period=ATR_PERIOD)    # 用于止损距离与仓位计算
        self.trade_count = 0          # 统计完成的交易次数
        self.buy_bar = -1             # 最近一笔买入成交所在的 bar（T+1 判定用）
        self.pending_sell = False     # 因 T+1 受限、待顺延执行的卖出
        self.entry_price = None       # 入场成交价（固定止盈判定用）
        self.stop_price = None        # 当前吊灯止损价（只升不降）

    def notify_order(self, order):
        if order.status != order.Completed:
            return
        if order.isbuy():
            self.buy_bar = len(self)              # 记录买入成交日，用于 T+1 判定
            # 入场时初始化止损价: 成交价 - N×ATR
            self.entry_price = order.executed.price
            self.stop_price = (self.entry_price
                               - ATR_STOP_MULT * self.atr[0])
            if self.p.verbose:
                print(f"  [买入] {self.data.datetime.date(0)} "
                      f"价 {self.entry_price:.2f} × {order.executed.size:.0f} 股, "
                      f"初始止损 {self.stop_price:.2f}")

    def _sell(self, reason):
        """卖出包装: 满足 T+1 则立即卖，否则标记顺延。"""
        if (not T1_RULE) or len(self) > self.buy_bar:
            self.close()
            self.pending_sell = False
            if self.p.verbose:
                print(f"  [{reason}] {self.data.datetime.date(0)} "
                      f"价 {self.data.close[0]:.2f}")
        else:
            self.pending_sell = True
            if self.p.verbose:
                print(f"  [T+1] {self.data.datetime.date(0)} {reason}受限，"
                      f"顺延至次一交易日")

    def next(self):
        close = self.data.close[0]

        if not self.position:                       # 空仓时寻找买点
            if self.crossover > 0:                  # 金叉 -> 买入
                # 固定风险仓位法: 仓位 = (总资金×单笔风险) ÷ 止损距离(N×ATR)
                stop_dist = ATR_STOP_MULT * self.atr[0]
                risk_amount = self.broker.getvalue() * RISK_PER_TRADE
                size = int(risk_amount / stop_dist / 100) * 100
                # 资金约束: 最多用 95% 现金，按一手=100股取整
                max_size = int(self.broker.getcash() * 0.95 / close / 100) * 100
                size = min(size, max_size)
                if size >= 100:
                    self.buy(size=size)
        else:                                       # 持仓: 管理止损与离场
            # 吊灯止损上移: 新止损 = 收盘 - N×ATR，只升不降
            self.stop_price = max(self.stop_price,
                                  close - ATR_STOP_MULT * self.atr[0])
            if self.pending_sell:                   # T+1 受限的卖出，尽早执行
                self._sell("顺延卖出")
            elif close < self.stop_price:           # 跌破吊灯止损位
                self._sell("止损")
            elif (TAKE_PROFIT > 0                   # 固定止盈(默认关闭)
                  and close >= self.entry_price * (1 + TAKE_PROFIT)):
                self._sell("止盈")
            elif self.crossover < 0:                # 死叉离场
                self._sell("死叉")

    def notify_trade(self, trade):
        if trade.isclosed:
            self.trade_count += 1
            self.pending_sell = False
            self.entry_price = None
            self.stop_price = None
            if self.p.verbose:
                print(f"  [第{self.trade_count}笔交易] "
                      f"毛利 {trade.pnl:.2f} | 净利 {trade.pnlcomm:.2f}")


def main():
    # ---------- 1. 获取并清洗数据 ----------
    df = fetch_daily_data(SYMBOL, START_DATE, END_DATE)
    print(f"标的: {SYMBOL} | 数据 {len(df)} 根日线 | "
          f"{df.index[0].date()} ~ {df.index[-1].date()}")

    # ---------- 2. 转换为 Backtrader 数据 feed ----------
    data = bt.feeds.PandasData(dataname=df)

    # ---------- 3. 配置 Cerebro ----------
    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(DualMAStrategy, fast=FAST_MA, slow=SLOW_MA)
    cerebro.broker.setcash(INIT_CASH)                    # 初始资金
    cerebro.broker.addcommissioninfo(AShareCommInfo())   # A股费用模型(佣金/印花税/过户费)

    # 常用分析器: 夏普比率、最大回撤
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe",
                        timeframe=bt.TimeFrame.Days, riskfreerate=0.0)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")

    # ---------- 4. 运行回测 ----------
    print(f"\n初始资金: {INIT_CASH:,.2f}")
    print(f"策略: MA{FAST_MA} / MA{SLOW_MA} 双均线交叉\n")
    results = cerebro.run()
    strat = results[0]

    # ---------- 5. 输出基础回测结果 ----------
    final_value = cerebro.broker.getvalue()
    sharpe = strat.analyzers.sharpe.get_analysis().get("sharperatio")
    dd = strat.analyzers.drawdown.get_analysis()
    print("\n========== 回测结果 ==========")
    print(f"期末资金  : {final_value:,.2f}")
    print(f"总收益率  : {(final_value / INIT_CASH - 1) * 100:.2f}%")
    print(f"完成交易  : {strat.trade_count} 笔")
    print(f"夏普比率  : {sharpe if sharpe is not None else 'N/A'}")
    print(f"最大回撤  : {dd.max.drawdown:.2f}%")
    print("===============================")

    # ---------- 6. 绘图（可选） ----------
    if PLOT:
        cerebro.plot()


if __name__ == "__main__":
    main()
