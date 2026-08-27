# -*- coding: utf-8 -*-
"""
第二课: 股票池工程 —— 动态指数成分股获取 + 剔除规则
====================================================
核心概念:
  1. 股票池来源: 用指数成分股(如沪深300)代替手工拍脑袋的股票列表
  2. ST 剔除   : ST/*ST/退市整理股风险极高且有交易限制，按名称识别剔除
  3. 新股剔除  : 上市不足一年的股票波动异常且因子缺乏历史，在选股时点剔除
                 （该逻辑在 stock_selection.select_stocks 的 first_dates 参数中）
  4. 停牌/涨跌停: 沿用第一课框架（停牌不可交易、涨停买不进、跌停卖不出）

局限性（诚实声明）:
  免费接口只能获取"当前时点"的成分股，拿不到"历史时点"的成分股名单，
  因此用今天的成分股回测过去天然带有幸存者偏差，结果会偏乐观。
  时点数据需要 Wind/聚宽等专业数据源，这是免费方案的天花板。

运行: 本模块为工具库，由 lesson2_selection.py 调用
"""

import os

import akshare as ak
import pandas as pd

CACHE_DIR = "data_cache"


def cons_cache_path(index_code: str) -> str:
    return os.path.join(CACHE_DIR, f"index_{index_code}_cons.csv")


def fetch_index_cons(index_code: str = "000300") -> tuple:
    """获取指数当前成分股。

    主源: 中证指数官网接口(index_stock_cons_csindex)；
    备用: 主源不可用时读取本地缓存（上次成功获取的名单）。

    返回: (DataFrame[code, name], 数据来源说明)
    """
    try:
        df = ak.index_stock_cons_csindex(symbol=index_code)
        out = df.rename(columns={"成分券代码": "code",
                                 "成分券名称": "name"})[["code", "name"]]
        out["code"] = out["code"].astype(str).str.zfill(6)
        os.makedirs(CACHE_DIR, exist_ok=True)
        out.to_csv(cons_cache_path(index_code), index=False)
        return out, "中证指数官网(实时)"
    except Exception as e:
        path = cons_cache_path(index_code)
        if os.path.exists(path):
            return pd.read_csv(path, dtype={"code": str}), "本地缓存(主源不可用)"
        raise RuntimeError(f"成分股获取失败且无缓存: {e}") from e


def filter_st(cons: pd.DataFrame) -> tuple:
    """剔除 ST / *ST / 退市整理股（按股票名称识别）。

    返回: (过滤后的 DataFrame, 被剔除的数量)
    """
    bad = cons["name"].str.contains("ST|退", regex=True, na=False)
    return cons[~bad].reset_index(drop=True), int(bad.sum())


def industry_map_path() -> str:
    return os.path.join(CACHE_DIR, "industry_map.csv")


def fetch_industry_map() -> dict:
    """获取行业分类 {股票代码: 行业名}（当前时点，带缓存）。

    主源: 新浪行业板块(stock_sector_spot + stock_sector_detail, 49 个行业, 稳定)；
    备用: 东财行业板块(stock_board_industry_name_em, 86 个行业, 常被断连)。
    再备用: 本地缓存；全部失败返回空 dict（调用方降级为全池模式）。
    局限: 同成分股问题——是当前时点的行业划分，历史回测有幸存者偏差。
    """
    try:
        mapping = {}
        try:                                        # 主源: 新浪(稳)
            boards = ak.stock_sector_spot(indicator="新浪行业")
            for i, row in boards.iterrows():
                try:
                    cons = ak.stock_sector_detail(sector=row["label"])
                    for code in cons["code"].astype(str).str.zfill(6):
                        mapping[code] = row["板块"]
                except Exception:
                    continue                     # 单个板块失败跳过
                if (i + 1) % 10 == 0:
                    print(f"  行业拉取进度 {i + 1}/{len(boards)}")
        except Exception:
            mapping = {}
        if not mapping:                             # 备用: 东财(常被断连)
            boards = ak.stock_board_industry_name_em()
            names = boards["板块名称"].tolist()
            for i, name in enumerate(names):
                try:
                    cons = ak.stock_board_industry_cons_em(symbol=name)
                    for code in cons["代码"].astype(str).str.zfill(6):
                        mapping[code] = name
                except Exception:
                    continue
        if not mapping:
            raise RuntimeError("所有行业数据源均失败")
        os.makedirs(CACHE_DIR, exist_ok=True)
        pd.DataFrame(list(mapping.items()),
                     columns=["code", "industry"]).to_csv(
            industry_map_path(), index=False)
        return mapping
    except Exception as e:
        if os.path.exists(industry_map_path()):
            df = pd.read_csv(industry_map_path(), dtype={"code": str})
            print(f"[提示] 行业接口不可用({type(e).__name__})，使用本地缓存")
            return dict(zip(df["code"], df["industry"]))
        print(f"[警告] 行业分类获取失败且无缓存: {e}，降级为全池模式")
        return {}


def filter_new_in_period(first_dates: pd.Series,
                         start: pd.Timestamp) -> int:
    """统计回测区间内才上市的股票数量（幸存者偏差观察点）。

    first_dates: 每只股票在数据面板中的首个交易日
    这些股票若不做新股剔除，会被"未来才存在"的数据非法选中。
    """
    valid = first_dates.dropna()
    return int((valid > start + pd.Timedelta(days=10)).sum())
