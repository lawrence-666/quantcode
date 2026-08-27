# -*- coding: utf-8 -*-
"""
第一课(v2): 多因子打分选股 + 月度调仓回测（生产级标准框架）
====================================================
股票池: 30 只固定大市值 A 股（可替换）
因子  : 动量(20日涨幅) + 低波动(20日有效波动率)，z-score 等权合成
规则  : 每月初收盘打分，选 Top N 按【逆波动率加权】持有，次日起生效
风控  : 持仓期内 ATR 吊灯止损，跌破次日卖出
增强  : 新增【止损冷静期】个股止损卖出后，N个调仓周期内禁止重新入选，解决低卖高买循环

v2 相比 v1 修正的标准项（此后所有回测代码的固定要求）:
  1. 数据  : 前复权(数据源已内置) + OHLC 完整面板(支持 ATR 等指标)
  2. 停牌  : 停牌股当日不参与波动率/动量计算，且不可被选入
  3. 涨跌停: 涨停不可买入、跌停不可卖出（成交约束，顺延执行）
  4. 滑点  : 买卖双边按百分比计入（权重框架中等价为额外成本）
  5. 仓位  : 逆波动率加权（低波多配、高波少配，风险平价的最简形式）
  6. 止损  : 持仓期内吊灯止损(close - N×ATR, 只升不降)，跌破次日卖出
  7. 新增冷静期风控：个股止损成交后，COOLING_PERIOD 个调仓周期内禁止再次入选
"""

import os

import numpy as np
import pandas as pd

from dual_ma_backtest import (COMMISSION, STAMP_DUTY, TRANSFER_FEE,
                              fetch_daily_data)

# ====================== 可修改参数 ======================
START_DATE = "20230101"      # 回测起始（含预热期数据）
END_DATE   = "20251231"      # 回测结束
TOP_N      = 5               # 每期持有股票数量
REBAL_FREQ = "M"             # 调仓频率: "M" 每月首个交易日 / "W" 每周
MOM_WIN    = 20              # 动量因子窗口（交易日）
VOL_WIN    = 20              # 波动率因子窗口（交易日）

# --- 交易成本与滑点 ---
SLIPPAGE   = 0.0005           # 滑点(双边各计): 大盘股经验值 0.05%~0.1%
BUY_COST   = COMMISSION + TRANSFER_FEE + SLIPPAGE          # 买入单边总成本
SELL_COST  = COMMISSION + TRANSFER_FEE + STAMP_DUTY + SLIPPAGE  # 卖出单边总成本

# --- 持仓期吊灯止损（与 dual_ma_backtest 同款思路）---
USE_STOP     = True          # 是否启用持仓期止损
ATR_PERIOD   = 14            # ATR 周期
ATR_STOP_MULT = 5.0          # 止损距离 = ATR × 倍数
COOLING_PERIOD = 0           # 【新增】止损冷静期：止损成交后，N个调仓周期禁止再次入选

# 固定股票池: 30 只跨行业大市值股。
# 替换方式: 换成任意 A 股代码 dict {代码: 名称}，或后续课程改为动态指数成分股
UNIVERSE = {
    "600519": "贵州茅台", "000858": "五粮液", "600809": "山西汾酒",
    "000568": "泸州老窖", "002304": "洋河股份", "600887": "伊利股份",
    "600036": "招商银行", "000001": "平安银行", "601166": "兴业银行",
    "601318": "中国平安", "600030": "中信证券", "300059": "东方财富",
    "000333": "美的集团", "000651": "格力电器", "002415": "海康威视",
    "002475": "立讯精密", "300750": "宁德时代", "002594": "比亚迪",
    "601012": "隆基绿能", "600276": "恒瑞医药", "601888": "中国中免",
    "600900": "长江电力", "601899": "紫金矿业", "600028": "中国石化",
    "601857": "中国石油", "600031": "三一重工", "601919": "中远海控",
    "600941": "中国移动", "601728": "中国电信", "600690": "海尔智家",
}

CACHE_DIR = "data_cache"     # 本地数据缓存，避免重复请求行情源
# ========================================================


def load_daily(symbol: str, universe: dict = None, start: str = None,
               end: str = None) -> pd.DataFrame:
    """获取单只股票日线 OHLCV（前复权，带本地 CSV 缓存）。

    备用方案已内置: fetch_daily_data 东财被限流时自动切换腾讯源，两源均为前复权。
    universe/start/end 为 None 时使用模块全局配置（第二课可传入自定义股票池）。
    """
    universe = UNIVERSE if universe is None else universe
    start = START_DATE if start is None else start
    end = END_DATE if end is None else end
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{symbol}.csv")
    df = None
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        # 缓存终点校验: 需覆盖到请求终点（终点在未来则到最近交易日，4天容忍）。
        # 起点校验仅对短请求(≤5年)生效: 长请求下腾讯源前复权基准随分红漂移、
        # 常截断早期历史，重拉也拿不到更早数据，只会造成重复下载风暴
        req_end = min(pd.Timestamp(end), pd.Timestamp.today().normalize())
        short_req = (req_end - pd.Timestamp(start)).days <= 365 * 5
        if df.index[-1] < req_end - pd.Timedelta(days=4) \
                or (short_req and df.index[0] >
                    pd.Timestamp(start) + pd.Timedelta(days=15)):
            df = None            # 区间不匹配，重新拉取
    if df is None:
        df = fetch_daily_data(symbol, start, end)
        df.to_csv(path)
        print(f"  [下载] {symbol} {universe.get(symbol, symbol)}: {len(df)} 根日线")
    # 按请求区间截取: 缓存可能比请求更长（其他课程拉过早一年数据），
    # 不截取会让本课的回测区间被缓存静默改变
    df = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return df[["open", "high", "low", "close", "volume"]]


def limit_pct(symbol: str, date: pd.Timestamp = None) -> float:
    """涨跌停幅度(日期感知): 主板 10%；科创板(68) 20%；
    创业板(30) 2020-08-24 注册制改革前 10%、之后 20%。
    长样本回测(如 2013 起)必须区分，否则早期创业板约束失真。
    """
    if symbol[:2] == "68":
        return 0.20
    if symbol[:2] == "30":
        if date is None or date >= pd.Timestamp("2020-08-24"):
            return 0.20
        return 0.10
    return 0.10


def zscore(s: pd.Series) -> pd.Series:
    """横截面 z-score 标准化: 消除因子量纲，使不同因子可直接相加。"""
    return (s - s.mean()) / s.std()


def build_panels(universe: dict = None, start: str = None,
                 end: str = None) -> dict:
    """拉取全池数据，拼成 OHLC 面板(行=日期, 列=股票)。

    停牌日在面板中为 NaN —— 这是后续所有停牌处理的依据。
    """
    universe = UNIVERSE if universe is None else universe
    frames = {}
    for sym in universe:
        try:
            frames[sym] = load_daily(sym, universe, start, end)
        except Exception as e:
            print(f"  [跳过] {sym} {universe.get(sym, sym)}: {type(e).__name__}: {e}")
    panels = {}
    for col in ["open", "high", "low", "close", "volume"]:
        p = pd.DataFrame({s: f[col] for s, f in frames.items()})
        panels[col] = p.sort_index().dropna(how="all")
    # 长样本清洗: 免费源前复权在长历史下常算出非正价格(分红除权累加超过股价,
    # 如茅台早期 qfq 到 -3 元)，且坏段散布在序列中间而非只在开头。
    # 处理: 非正价格整段掩码为 NaN(视同停牌)；收益计算必须基于 ffill 序列，
    # 坏段收益率自然为 0，不产生假跳变
    c = panels["close"]
    bad = c <= 0
    n_bad = int(bad.sum().sum())
    if n_bad:
        # 坏段边缘的"微小正数"也是伪数据(如神华 2015-06 的 1.76 元)，前后各扩 1 天
        bad = bad | bad.shift(1).fillna(False) | bad.shift(-1).fillna(False)
        for col in ["open", "high", "low", "close"]:
            panels[col] = panels[col].mask(bad)
        print(f"  [清洗] {(bad.sum() > 0).sum()} 只股票共 {n_bad} 个非正价格"
              f"已掩码(前复权长历史伪数据, 含坏段边缘)")
    # 跳变修复(多轮): 免费源伪数据/配股除权会造成超涨跌停的假跳变。
    # 两种处理: ①跳点前历史追溯复权(乘当日缩放比, 序列恢复连续);
    # ②若跳点前值是坏段残留的微小价(远低于未来价格中位数)则掩码。
    # 阈值 0.30: 涨跌停极限 20%, 30% 以上单日波动对沪深300成分股必伪
    for _round in range(6):
        c = panels["close"]
        glitch = c.pct_change().abs() > 0.30
        if not glitch.any().any():
            break
        fut_med = c.median()                       # 全期价格中位数(判坏段残留)
        for col in ["open", "high", "low", "close"]:
            panels[col] = panels[col].copy()
        n_fix = 0
        for sym in c.columns:
            ev_days = glitch[sym][glitch[sym]].index
            for dt in ev_days:                     # 时间正序逐个处理
                past = panels["close"][sym].loc[:dt].dropna()
                if len(past) < 2:
                    continue
                prev, cur = past.iloc[-2], past.iloc[-1]
                if prev < 0.05 * fut_med[sym]:     # 前值是坏段残留微小价(近零垃圾值) → 掩码
                    for col in ["open", "high", "low", "close"]:
                        panels[col].loc[dt, sym] = np.nan
                else:                              # 真实除权类事件 → 追溯复权
                    ratio = cur / prev
                    mask_past = panels["close"].index < dt
                    for col in ["open", "high", "low", "close"]:
                        panels[col].loc[mask_past, sym] *= ratio
                n_fix += 1
        print(f"  [清洗] 第{_round+1}轮: 修复 {n_fix} 个>30% 跳变点")
    return panels


def select_stocks(close: pd.DataFrame, ret: pd.DataFrame,
                  date: pd.Timestamp, cooling_blacklist: list = None,
                  first_dates: pd.Series = None,
                  min_history_days: int = 365) -> pd.Series:
    """在调仓日收盘后打分选股（只用 ≤date 的数据，无未来函数）。
    新增：过滤处于止损冷静期的标的

    停牌修正: 波动率只统计窗口内的实际交易日(剔除停牌)；
    动量取最近一个实际交易日相对 20 个交易日前的涨幅；
    信号日停牌/数据不足的股票直接剔除（不可交易）。
    新股剔除: 传入 first_dates 时，上市不足 min_history_days 天的股票不入选（第二课）。
    """
    cooling_blacklist = cooling_blacklist or []
    win = close.loc[:date]
    if len(win) < max(MOM_WIN, VOL_WIN) + 2:
        return pd.Series(dtype=float)          # 数据不足（回测开头预热期）
    traded = win.notna()                       # 实际有交易的 (日期×股票) 掩码
    mom, vols = {}, {}  # 动量, 波动率
    for sym in close.columns:
        if sym in cooling_blacklist:
            continue  # 冷静期黑名单，直接跳过，不参与选股打分
        if sym not in traded.columns:
            continue
        if first_dates is not None:            # 新股剔除（时点正确: 用信号日判断）
            fd = first_dates[sym] if sym in first_dates.index else pd.NaT
            if pd.isna(fd) or (date - fd).days < min_history_days:
                continue
        t = traded[sym]
        if (not t.iloc[-1]) or t.sum() < 15:   # 停牌中或有效数据太少
            continue
        idx = t[t].index
        if len(idx) <= MOM_WIN:
            continue
        mom[sym] = win[sym].loc[idx[-1]] / win[sym].loc[idx[-MOM_WIN - 1]] - 1 # 动量 = 最后一日收价 / 20 日前收价 - 1
        vols[sym] = ret[sym].loc[idx[-VOL_WIN:]].std()   # 停牌日已天然剔除，计算20日波动率
    mom, vols = pd.Series(mom, dtype=float), pd.Series(vols, dtype=float)
    if len(mom) < 2:
        return pd.Series(dtype=float)          # 可选股票太少，无法打分
    score = zscore(mom) - zscore(vols)         # 低波为负向因子
    return score.nlargest(TOP_N)


def inv_vol_weights(picked: list, ret: pd.DataFrame,
                    date: pd.Timestamp) -> pd.Series:
    """逆波动率加权: w ∝ 1/σ，归一化后和为 1。

    风险平价的最简形式——低波股多配、高波股少配，使各持仓的
    风险贡献趋于均衡（等权 = 风险完全交给波动率大的股票主导）。
    """
    iv = {}
    for sym in picked:
        idx = ret[sym].loc[:date].dropna().index #剔除了停牌日的有效收益率的交易日列表
        v = ret[sym].loc[idx[-VOL_WIN:]].std() if len(idx) >= VOL_WIN else np.nan # 计算20日波动率
        if v and not np.isnan(v) and v > 0:
            iv[sym] = 1.0 / v
    if not iv:
        return pd.Series(1 / len(picked), picked)    # 兜底: 退化为等权
    w = pd.Series(iv)  #用波动率的倒数作为权重，波动率越低权重越高
    return w / w.sum() #归一化处理，使权重和为1


def run_backtest(panels: dict, rebal_dates: set,
                 first_dates: pd.Series = None,
                 selector=None) -> tuple:
    """逐日推进回测。

    时序铁律（防未来函数）: 收盘生成信号 -> 次日收盘执行。
    成交约束: 执行日涨停不可买、跌停不可卖（顺延到下一交易日再试）。
    止损冷静期: 止损成交后 COOLING_PERIOD 个调仓周期内禁止再入选。
    selector: 可选自定义选股函数 (close, ret, date, blacklist, first_dates)
              -> pd.Series(权重或得分)，传入时替代默认 select_stocks（第四课用）。
    """
    close = panels["close"]
    ret = close.ffill().pct_change()           # 停牌价格冻结，收益为 0
    high, low = panels["high"], panels["low"]

    # --- ATR 面板（吊灯止损用；TR 用前收计算，停牌缺口计入复牌日）---
    prev_c = close.ffill().shift(1)
    tr = pd.DataFrame(
        np.maximum.reduce([(high - low).values,
                           (high - prev_c).abs().values,
                           (low - prev_c).abs().values]),
        index=close.index, columns=close.columns)
    atr = tr.rolling(ATR_PERIOD, min_periods=1).mean()

    weights = pd.Series(dtype=float)           # 当前持仓权重
    stops = {}                                 # 吊灯止损价 {代码: 止损价}
    pending_rebal, pending_sells = None, []
    equity, records = 1.0, []
    rebal_log, stop_log = [], []

    # 【冷静期相关初始化】
    rebal_list = sorted(list(rebal_dates))
    rebal_index_map = {dt: idx for idx, dt in enumerate(rebal_list)}
    cooling_records = []   # list[(symbol, unlock_rebal_idx)]

    dates = list(close.index)
    for i, date in enumerate(dates):
        # ---- 1) 执行昨日收盘定下的调仓（含涨跌停约束）----
        if pending_rebal is not None:
            target_w = pending_rebal
            prev_ret = ret.loc[date]
            # 涨停买不进（停牌/复牌日 NaN 视为可交易）
            buyable = [s for s in target_w.index
                       if target_w[s] > weights.get(s, 0)
                       and (np.isnan(prev_ret[s])
                            or prev_ret[s] <= limit_pct(s, date) - 0.002)]
            blocked_buy = [s for s in target_w.index if s not in buyable
                           and target_w[s] > weights.get(s, 0)]
            new_w = target_w[target_w.index.isin(buyable)]
            if len(new_w):
                new_w = new_w / new_w.sum()    # 买不进的部分留现金
            delta = new_w.sub(weights, fill_value=0.0)
            # 卖出端: 跌停卖不出，该部分继续持有
            sells = delta[delta < 0]
            unsellable = [s for s in sells.index
                          if not np.isnan(prev_ret[s])
                          and prev_ret[s] <= -limit_pct(s, date) + 0.002]  # 跌停卖不出
            if unsellable:
                keep = weights[unsellable]
                new_w = new_w.add(keep, fill_value=0.0)
                delta = new_w.sub(weights, fill_value=0.0)
            buy_amt, sell_amt = delta[delta > 0].sum(), (-delta[delta < 0]).sum()
            equity *= (1 - buy_amt * BUY_COST - sell_amt * SELL_COST)
            # 新进持仓初始化吊灯止损价
            for s in new_w.index:
                if s not in weights and not np.isnan(atr.loc[date, s]):
                    stops[s] = close.loc[date, s] - ATR_STOP_MULT * atr.loc[date, s]
            rebal_log.append((date, list(new_w.index), blocked_buy, unsellable))
            weights, pending_rebal = new_w, None

        # ---- 2) 执行昨日标记的止损卖出（跌停卖不出则顺延）----
        still_blocked = []
        for s in pending_sells:
            if s not in weights.index:
                continue
            r_today = ret.loc[date, s]
            # 停牌或跌停都卖不出，顺延到下一交易日
            if np.isnan(r_today) or r_today <= -limit_pct(s, date) + 0.002:
                still_blocked.append(s)
                continue
            w = weights[s]
            new_w = weights.drop(s)
            equity *= (1 - w * SELL_COST)
            stop_log.append((date, s, close.loc[date, s]))
            weights = new_w                    # 卖出资金留现金，待下次调仓
            stops.pop(s, None)

            # =====【新增】成功止损成交，写入冷静期记录 =====
            if date in rebal_index_map:
                current_r_idx = rebal_index_map[date]
            else:
                # 当前不是调仓日，找到下一期调仓序号作为基准
                future_rebal = [ridx for ridx, dt in enumerate(rebal_list) if dt > date]
                current_r_idx = future_rebal[0] if future_rebal else len(rebal_list)
            unlock_idx = current_r_idx + COOLING_PERIOD
            cooling_records.append((s, unlock_idx))

        pending_sells = still_blocked

        # ---- 3) 当日组合收益（权重按价格漂移自然变化）----
        if len(weights):
            r = ret.loc[date, weights.index]
            # 最后防线: 长样本免费数据可能有漏网的伪跳变。单日 -99.5% 以下必伪，
            # 按停牌处理(收益=0)；正向限 +60%(涵盖复牌补涨极限)，防止伪跳变
            # 膨胀权重后在下次调仓的卖出成本里打穿净值
            r = r.clip(lower=-0.995, upper=0.60).fillna(0.0)
            equity *= (1 + (weights * r).sum())
            #weights 代表各股票市值占账户净值的比例
            weights = weights.mul(1 + r)       # 价格漂移: 权重自然变化，不强行归一：个股上涨，市值变大，占比自动抬高；下跌占比降低
        records.append(equity)

        # ---- 4) 收盘后: 吊灯止损上移与触发判断（明日执行）----
        if USE_STOP and len(weights):
            for s in list(weights.index):
                a, c = atr.loc[date, s], close.loc[date, s]
                if np.isnan(a) or s in pending_sells:
                    continue
                stops[s] = max(stops.get(s, c - ATR_STOP_MULT * a),
                               c - ATR_STOP_MULT * a)   # 只升不降
                if c < stops[s]:
                    pending_sells.append(s)

        # ---- 5) 收盘后打分（信号明日生效）----
        if date in rebal_dates:
            current_r_idx = rebal_index_map[date]
            # 清理冷静期：筛选未到期标的，生成黑名单
            cooling_blacklist = [sym for sym, unlock_idx in cooling_records if unlock_idx > current_r_idx]
            if selector is not None:
                picked = selector(close, ret, date,
                                  cooling_blacklist, first_dates)
                if len(picked):
                    pending_rebal = inv_vol_weights(list(picked.index), ret, date)
                else:
                    pending_rebal = pd.Series(dtype=float)   # 空序列=清仓(防守空仓模式)
            else:
                picked = select_stocks(close, ret, date,
                                       cooling_blacklist=cooling_blacklist,
                                       first_dates=first_dates)
                if len(picked):
                    pending_rebal = inv_vol_weights(list(picked.index), ret, date)

    nav = pd.Series(records, index=close.index, name="nav")
    return nav, rebal_log, stop_log


def perf_stats(nav: pd.Series) -> dict:
    """基础绩效指标: 年化收益/波动、夏普、最大回撤。"""
    ret = nav.pct_change().dropna()
    years = len(nav) / 252
    cagr = nav.iloc[-1] ** (1 / years) - 1
    vol = ret.std() * np.sqrt(252)
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0
    dd = (nav / nav.cummax() - 1).min()
    return dict(total=nav.iloc[-1] - 1, cagr=cagr, vol=vol,
                sharpe=sharpe, mdd=dd)


def main():
    print(f"股票池: {len(UNIVERSE)} 只 | 区间: {START_DATE} ~ {END_DATE} "
          f"| 每期持有 Top {TOP_N} | 滑点 {SLIPPAGE:.3%} | "
          f"止损 {'ATR×%.1f' % ATR_STOP_MULT if USE_STOP else '关闭'} "
          f"| 止损冷静期 {COOLING_PERIOD} 个调仓周期\n")

    panels = build_panels()
    close = panels["close"]
    print(f"\n数据面板: {close.shape[0]} 个交易日 × {close.shape[1]} 只股票")
    # 停牌统计（本池为大市值股，停牌极少）
    n_suspend = int(close.isna().sum().sum())
    print(f"停牌缺失: {n_suspend} 个(日期×股票)单元格，已按停牌规则处理")

    rebal_dates = set(close.groupby(close.index.to_period(REBAL_FREQ))
                      .apply(lambda g: g.index[0]))

    nav, rebal_log, stop_log = run_backtest(panels, rebal_dates)

    bench_ret = close.ffill().pct_change().fillna(0.0).mean(axis=1)
    bench = (1 + bench_ret).cumprod()
    bench = bench / bench.iloc[0]

    print("\n========== 调仓记录（前 5 期） ==========")
    for date, hold, blk_b, blk_s in rebal_log[:5]:
        names = [UNIVERSE[s] for s in hold]
        extra = ""
        if blk_b:
            extra += f" [涨停未买入:{','.join(UNIVERSE[s] for s in blk_b)}]"
        if blk_s:
            extra += f" [跌停未卖出:{','.join(UNIVERSE[s] for s in blk_s)}]"
        print(f"{date.date()} -> {' '.join(names)}{extra}")
    print(f"... 共 {len(rebal_log)} 期")

    if stop_log:
        print("\n========== 持仓期止损触发 ==========")
        for date, s, px in stop_log:
            print(f"{date.date()} 卖出 {UNIVERSE[s]} @ {px:.2f}")
    else:
        print("\n持仓期内无止损触发")

    s, b = perf_stats(nav), perf_stats(bench)
    print("\n========== 回测结果对比 ==========")
    print(f"{'指标':<10}{'策略(v2轮动)':>14}{'基准(等权持有)':>14}")
    print(f"{'总收益率':<10}{s['total']:>14.2%}{b['total']:>14.2%}")
    print(f"{'年化收益':<10}{s['cagr']:>14.2%}{b['cagr']:>14.2%}")
    print(f"{'年化波动':<10}{s['vol']:>14.2%}{b['vol']:>14.2%}")
    print(f"{'夏普比率':<10}{s['sharpe']:>14.2f}{b['sharpe']:>14.2f}")
    print(f"{'最大回撤':<10}{s['mdd']:>14.2%}{b['mdd']:>14.2%}")
    print("====================================")

    out = pd.DataFrame({"strategy": nav, "benchmark": bench})
    out.to_csv("selection_result.csv")
    print("\n净值曲线已保存: selection_result.csv")


if __name__ == "__main__":
    main()