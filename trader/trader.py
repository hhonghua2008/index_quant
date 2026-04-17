import os
import sys
import numpy as np
import pandas as pd
import math
import dataclasses
import copy
from dataclasses import dataclass, field, asdict
import argparse
from datetime import datetime, timedelta, date as dt_date
import logging
from typing import Any, Optional, Union, List, Tuple
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

sys.path.append(parent_dir)
sys.path.insert(0, ".")

from config.log_utils import get_logger
from trader.fake_client import BidInfo, FakeClient


def _normalize_split_dates(raw: Any) -> List[int]:
    """与 backtest/backtest.py 一致：split_date 可为整数、字符串或列表。"""
    if raw is None:
        return []
    if isinstance(raw, (int, float)):
        return [int(raw)]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        return [int(s.replace("-", ""))]
    return [int(d) for d in raw]


def _build_trader_segments(
    start_date: int, end_date: int, split_date_raw: Any
) -> Optional[List[tuple]]:
    """与 backtest._build_segments 一致：按 split_date 切 [start_date, end_date]。"""
    split_dates = _normalize_split_dates(split_date_raw)
    if not split_dates:
        return None
    if not start_date or not end_date:
        return None
    split_dates = sorted(split_dates)
    segments = []
    seg_start = start_date
    for sd in split_dates:
        if seg_start <= sd <= end_date:
            segments.append((seg_start, sd))
            y, m, d = sd // 10000, (sd % 10000) // 100, sd % 100
            dt = dt_date(y, m, d) + timedelta(days=1)
            seg_start = dt.year * 10000 + dt.month * 100 + dt.day
    if seg_start <= end_date:
        segments.append((seg_start, end_date))
    return segments if len(segments) > 1 else None


def _max_drawdown_from_capitals(capitals: list) -> float:
    if len(capitals) == 0:
        return 0.0
    s = pd.Series(capitals, dtype=float)
    return float((s / s.expanding().max() - 1).min())


# 逻辑名（HS300/ZZ500）→ Tushare 指数 ts_code；须出现在 usim tickers 且 market 有 index_daily 写入的列
_DEFAULT_INDEX_BENCHMARK_TS = {
    "HS300": "000300.SH",
    "ZZ500": "000905.SH",
    "CSI300": "000300.SH",
    "CSI500": "000905.SH",
}


def _univ_int_dates(univ) -> list:
    """usim 交易日序列 -> int YYYYMMDD 列表（与 univ.ret 行对齐）。"""
    raw = getattr(univ, "dates", None)
    if raw is None:
        return []
    # dates 常为 numpy.ndarray，不能用 `dates or []`（多元素 array 布尔值歧义）
    arr = np.asarray(raw).reshape(-1)
    out = []
    for d in arr:
        try:
            out.append(int(d))
        except (TypeError, ValueError):
            continue
    return out


def _benchmark_capitals_from_daily_returns(daily_ret: np.ndarray, init_cash: float) -> list:
    """
    由成分加权日收益序列复利得到名义净值（与 init_cash 同量纲）。
    daily_ret: 与 univ 日历对齐的一维数组；非有限值当日视为 0 收益。
    """
    c = float(init_cash)
    capitals = [c]
    for r in np.asarray(daily_ret, dtype=float).reshape(-1):
        if np.isfinite(r):
            c = c * (1.0 + float(r))
        capitals.append(c)
    return capitals


def _benchmark_slice_for_date_range(
    univ,
    index_name: str,
    date_start: int,
    date_end: int,
    init_cash: float,
) -> Optional[Tuple[list, list]]:
    """
    在 [date_start, date_end] 日历区间内，用 univ.ret 与 derive_index_return 计算指数名义净值序列。
    返回 (capitals, univ_dates_int_in_range)；失败返回 None。
    """
    if univ is None or not hasattr(univ, "derive_index_return") or not hasattr(univ, "ret"):
        return None
    ret = getattr(univ, "ret", None)
    if ret is None:
        return None
    dates = _univ_int_dates(univ)
    if len(dates) != ret.shape[0]:
        return None
    try:
        idx_r = np.asarray(univ.derive_index_return(index_name, ret), dtype=float).reshape(-1)
    except Exception:
        return None
    if idx_r.size != len(dates):
        return None
    i0 = next((i for i, d in enumerate(dates) if d >= int(date_start)), None)
    if i0 is None:
        return None
    i1 = -1
    for i in range(len(dates) - 1, -1, -1):
        if dates[i] <= int(date_end):
            i1 = i
            break
    if i1 < i0:
        return None
    sub_r = idx_r[i0 : i1 + 1]
    capitals = _benchmark_capitals_from_daily_returns(sub_r, init_cash)
    sub_dates = dates[i0 : i1 + 1]
    return capitals, sub_dates


def _benchmark_slice_official_close(
    univ,
    close_2d: np.ndarray,
    col_idx: int,
    date_start: int,
    date_end: int,
    init_cash: float,
) -> Optional[Tuple[list, list]]:
    """
    官方点位口径：用 BaseData/close 中该指数 ts 列，区间内 close 相对首日有效收盘比 × init_cash 得到名义净值，再算回撤。
    """
    dates = _univ_int_dates(univ)
    if not dates or close_2d.ndim != 2 or close_2d.shape[0] != len(dates):
        return None
    if col_idx < 0 or col_idx >= close_2d.shape[1]:
        return None
    i0 = next((i for i, d in enumerate(dates) if d >= int(date_start)), None)
    if i0 is None:
        return None
    i1 = -1
    for i in range(len(dates) - 1, -1, -1):
        if dates[i] <= int(date_end):
            i1 = i
            break
    if i1 < i0:
        return None
    sub = np.asarray(close_2d[i0 : i1 + 1, col_idx], dtype=float)
    filled = pd.Series(sub).ffill().values.astype(float)
    base = None
    base_i = None
    for i, v in enumerate(filled):
        if np.isfinite(v) and v > 0:
            base = float(v)
            base_i = i
            break
    if base is None or base <= 0:
        return None
    nav = (init_cash * (filled / base)).tolist()
    sub_dates = dates[i0 : i1 + 1]
    return nav, sub_dates


class HoldAnalysis:

    @dataclasses.dataclass
    class Config:
        init_cash: float
        upath: str
        hold_path: str
        start_date: int = None
        end_date: int = None
        trade_fee: float = 0.0  # 交易手续费率，例如万分之三为 0.0003
        sell_tax: float = 0.0  # 卖出印花税率，例如万分之五为 0.0005
        buy_price: str = "open"  # 买入价格类型：'vwap' 使用第二天的 VWAP 价格，'open' 使用第二天的 open 价格（默认）
        sell_price: str = "open"  # 卖出价格类型：'vwap' 使用第二天的 VWAP 价格，'open' 使用第二天的 open 价格（默认）
        # True：hold 含负权重（多空）；连续份额调仓、不按 100 股取整；放宽涨跌停（指数）
        index_mode: bool = False
        # 按净值比例作为调仓名义基数（仅缩放 book_size，不改动 init_cash）。<1 留现金缓冲，缓解 index 连续买入时现金不足
        position_ratio: float = 1.0
        # 与 backtest 一致：分段统计（整数日期或列表，如 [20251231]）
        split_date: Optional[Union[int, str, List]] = None
        # index_mode 下：额外输出若干指数基准；[] 关闭
        # None 且 index_mode=True 时默认 ['HS300', 'ZZ500']
        index_benchmarks: Optional[List[str]] = None
        # official_close: 用 BaseData/close 中对应 ticker 列（窄宇宙「每列一只指数」时即为官方 index_daily close）
        # constituent_weighted: pearson derive_index_return（{name}/weight.npy × ret），全市场成分宇宙时用
        index_benchmark_method: str = "official_close"
        # 逻辑名 → ts_code（与 hold 列 / tickers.npy 一致），如 { HS300: "000300.SH" }；也可把 index_benchmarks 直接写成 ts_code
        index_benchmark_ts_map: Optional[dict] = None


    def __init__(self, **config):
        logger = None
        if 'logger' in config:
            logger = config['logger']
        # --log 时仅文件落盘，最终统计另经 _summary_line 打印到 stdout
        self.summary_to_stdout = bool(config.pop('summary_to_stdout', False))

        self.init_logger(logger)

        filtered_config = self.filter_params(self.Config, config)
        self.config = self.Config(**filtered_config)
        
        # 验证价格配置
        if self.config.buy_price not in ["vwap", "open"]:
            raise ValueError(f"buy_price must be 'vwap' or 'open', got '{self.config.buy_price}'")
        if self.config.sell_price not in ["vwap", "open"]:
            raise ValueError(f"sell_price must be 'vwap' or 'open', got '{self.config.sell_price}'")
        
        # Detect file format and load data (always convert to shares format internally)
        self.is_shares_format = self._detect_file_format(self.config.hold_path)
        self.shares_df = self._load_hold_data(self.config.hold_path)
        
        # Get unique dates from shares_df
        dates = self.shares_df['index'].unique()
        
        # Ensure dates are integers and sorted
        dates = sorted([int(d) for d in dates if pd.notna(d)])
        
        if len(dates) == 0:
            raise ValueError(f"No valid dates found in hold file: {self.config.hold_path}")
        
        # Set start_date and end_date from hold file if not provided
        hold_start_date = dates[0]
        hold_end_date = dates[-1]
        
        if self.config.start_date is None:
            self.config.start_date = hold_start_date
        if self.config.end_date is None:
            self.config.end_date = hold_end_date
        
        # Ensure start_date and end_date are integers
        if isinstance(self.config.start_date, str):
            self.config.start_date = int(self.config.start_date)
        if isinstance(self.config.end_date, str):
            self.config.end_date = int(self.config.end_date)
        
        # Validate date range
        if self.config.start_date > self.config.end_date:
            raise ValueError(f"Invalid date range: start_date ({self.config.start_date}) > end_date ({self.config.end_date})")
        
        # Ensure dates are within hold file range (to avoid universe lookup issues)
        # Use hold file dates as the source of truth
        self.config.start_date = max(self.config.start_date, hold_start_date)
        self.config.end_date = min(self.config.end_date, hold_end_date)
        
        self.logger.info(f"Date range: {self.config.start_date} to {self.config.end_date} (from hold file: {hold_start_date} to {hold_end_date})")
        
        # Check if dates are within reasonable range (basic validation)
        if self.config.start_date < 20000000 or self.config.start_date > 30000000:
            self.logger.warning(f"Start date {self.config.start_date} seems unusual, may cause issues")
        if self.config.end_date < 20000000 or self.config.end_date > 30000000:
            self.logger.warning(f"End date {self.config.end_date} seems unusual, may cause issues")

        pr = float(getattr(self.config, "position_ratio", 1.0))
        if pr <= 0:
            self.logger.warning(f"position_ratio={pr} 无效，改用 1.0")
            pr = 1.0
        else:
            pr = min(1.0, pr)
        self.config.position_ratio = pr
        if pr < 1.0:
            self.logger.info(f"position_ratio={pr}（调仓名义 = 净值 × {pr}）")

        config_dict = asdict(self.config)
        del config_dict['hold_path']

        self.trader = FakeClient(**config_dict, logger = self.logger)
        self.index_mode = bool(getattr(self.config, "index_mode", False))

    def init_logger(self, logger):
        if logger == None:
            class_name = type(self).__name__
            self.logger = get_logger(f'./{class_name}.log')
        else:
            self.logger = logger


    def filter_params(self, data_class, data):
        fields = data_class.__dataclass_fields__.keys()
        return {k:v for k, v in data.items() if k in fields}

    def _book_size_for_hold(self, capital: float) -> float:
        """hold 权重换算份额时的名义基数（已乘 position_ratio）。"""
        return float(capital) * float(getattr(self.config, "position_ratio", 1.0))

    def _detect_file_format(self, file_path):
        """Detect if the file is in shares.csv format (long format) or hold.csv format (wide format)"""
        # Read first few lines to detect format
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
        
        # Check if it has 'ticker' and 'shares' columns (shares.csv format)
        if 'ticker' in first_line.lower() and 'shares' in first_line.lower():
            return True
        return False

    def _load_hold_data(self, file_path):
        """
        Load hold data and convert to shares format (long format: index, ticker, shares).
        This is the unified internal format for trading simulation.
        """
        if self.is_shares_format:
            # Load shares.csv (already in long format: index, ticker, shares)
            df = pd.read_csv(file_path)
            # Convert index column to int if needed (for date matching)
            if not pd.api.types.is_numeric_dtype(df['index']):
                df['index'] = pd.to_numeric(df['index'], errors='coerce')
            df['index'] = df['index'].astype(int)
            # Remove any rows with invalid index
            df = df.dropna(subset=['index'])
            # Aggregate duplicates (sum shares if same date+ticker appears multiple times)
            df = df.groupby(['index', 'ticker'])['shares'].sum().reset_index()
            return df
        else:
            # Load hold.csv (wide format: index as rows, stock codes as columns, weights as values)
            # Convert to shares format (long format)
            hold_df = pd.read_csv(file_path, index_col=[0])
            # Reset index to get date as a column
            hold_df = hold_df.reset_index()
            # The first column should be the date/index column
            index_col_name = hold_df.columns[0]
            # Melt from wide to long format
            shares_df = hold_df.melt(
                id_vars=[index_col_name],
                var_name='ticker',
                value_name='weight'
            )
            # Rename index column to 'index' for consistency
            shares_df = shares_df.rename(columns={index_col_name: 'index'})
            # Convert index to int type
            shares_df['index'] = shares_df['index'].astype(int)
            # Filter out zero and NaN weights
            shares_df = shares_df[shares_df['weight'].notna() & (shares_df['weight'] != 0)]
            return shares_df

    
    def get_current_shares(self, position_dict):
        """Get current shares from position dict"""
        current_shares = {}
        for stock_id, position in position_dict.items():
            current_shares[stock_id] = position.share
        return current_shares

    def _get_bid_price(self, stock_info, bid_type, date, stock_id):
        """
        根据配置和交易类型获取买入/卖出价格
        
        Args:
            stock_info: StockInfo 对象
            bid_type: 0 表示买入，1 表示卖出
            date: 日期
            stock_id: 股票代码
            
        Returns:
            float: 交易价格
        """
        # 根据 bid_type 选择对应的价格配置
        # bid_type: 0 = buy, 1 = sell
        price_type = self.config.buy_price if bid_type == 0 else self.config.sell_price
        
        if price_type == "vwap":
            # 使用 VWAP 价格，如果 VWAP 不可用则回退到 open 价格
            if hasattr(stock_info, 'vwap') and not (np.isnan(stock_info.vwap) or stock_info.vwap <= 0):
                return stock_info.vwap
            else:
                self.logger.warning(f'({date}, {stock_id}) VWAP not available, falling back to open price')
                return stock_info.open
        else:  # price_type == "open"
            return stock_info.open 


    def print_bid_info(self, bid_info_list, date):
        infos = []
        for bid_info in bid_info_list:
            infos.append([bid_info.stock_id, 'sell' if bid_info.bid_type else 'buy', bid_info.bid_shares, bid_info.bid_price, bid_info.weight, date])

        df = pd.DataFrame(infos, columns = ['stock_id', 'bid_type', 'bid_shares', 'bid_price', 'weight', 'date'])
        self.logger.info(f'bid_info = \n{df}')
        return


    def get_bid_infos(self, date, shares_data):
        """
        Generate bid infos from shares data (long format DataFrame).
        shares_data should be a DataFrame with columns: index, ticker, shares/weight
        """
        account = self.trader.get_account(date)
        position_dict = {s.stock_id:s for s in account.positions}
        book_size = self._book_size_for_hold(float(account.capital))
        buy_info_list = []
        sell_info_list = []
        
        # Check if shares_data contains weights (from hold.csv) or shares (from shares.csv)
        is_weight_format = 'weight' in shares_data.columns
        
        for _, row in shares_data.iterrows():
            stock_id = row['ticker']
            
            # Get value based on format
            if is_weight_format:
                value = row.get('weight', 0)
            else:
                value = row.get('shares', 0)
            
            # Skip zero or NaN values
            if pd.isna(value) or value == 0:
                continue
                
            stock_info = self.trader.get_nextday_stock_info(date, stock_id)
            if stock_info is None:
                self.logger.info(f'({date}, {stock_id}) stock_info is None.')
                continue
            if stock_info.close_prev is None:
                self.logger.info(f'({date}, {stock_id}) bid_price is None.')
                continue
            
            # Convert to shares: if weight format, calculate shares; if shares format, use directly
            if is_weight_format:
                # Value is weight, calculate expected shares
                weight = value
                if stock_info.close_prev is None or stock_info.close_prev <= 0 or book_size <= 0:
                    self.logger.warning(f'({date}, {stock_id}) Invalid close_prev ({stock_info.close_prev}) or book_size ({book_size}), skipping')
                    continue
                expected_shares = book_size * weight / stock_info.close_prev
            else:
                # Value is already shares
                expected_shares = value
                # Calculate weight for logging purposes
                weight = value * stock_info.close_prev / book_size if book_size > 0 else 0
            
            bid_shares = expected_shares
            if stock_id in position_dict.keys():
                bid_shares -= position_dict[stock_id].share
            bid_type = bid_shares < 0
            bid_shares = (np.round(abs(bid_shares) / 100) * 100).astype(int)
            if bid_shares <= 0:
                continue
            
            # 根据配置和交易类型选择价格
            real_bid_price = self._get_bid_price(stock_info, bid_type, date, stock_id)
#            real_bid_price = stock_info.close
            bid_info = BidInfo()
            bid_info.stock_id = stock_id
            bid_info.bid_type = bid_type
            bid_info.bid_shares = bid_shares
            bid_info.bid_price = real_bid_price
            bid_info.weight = weight
            if bid_type == 0:
                buy_info_list.append(bid_info)
            else:
                sell_info_list.append(bid_info)

        # 清空原有股票
        trade_stock_ids = set(shares_data['ticker'].unique())
        for stock_id, position in position_dict.items():
            if stock_id not in trade_stock_ids:
                bid_type = 1
                bid_shares = position.share
                nextday_stock_info = self.trader.get_nextday_stock_info(date, stock_id)
                if nextday_stock_info is None:
                    self.logger.info(f'({date}, {stock_id}) stock_info is None.')
                    continue
                
                # 根据配置和交易类型选择价格（清仓是卖出操作，bid_type=1）
                real_bid_price = self._get_bid_price(nextday_stock_info, bid_type, date, stock_id)
#                real_bid_price = stock_info.close
                bid_info = BidInfo()
                bid_info.stock_id = stock_id
                bid_info.bid_type = bid_type
                bid_info.bid_shares = bid_shares
                bid_info.bid_price = real_bid_price
                bid_info.weight = 0
                sell_info_list.append(bid_info)

        self.logger.info(f'sell_info_list length = {len(sell_info_list)}, buy_info_list length = {len(buy_info_list)}')
        bid_info_list = sell_info_list + buy_info_list
        return bid_info_list

    def _resolve_ticker(self, raw: str):
        """hold 列名与 usim tickers.npy 对齐（如 SH000300 ↔ 000300.SH）。"""
        t = str(raw).strip()
        tickers = self.trader.tickers
        if t in tickers:
            return t
        if t.startswith("SH") and len(t) >= 8:
            cand = f"{t[2:]}.SH"
            if cand in tickers:
                return cand
        if t.startswith("SZ") and len(t) >= 8:
            cand = f"{t[2:]}.SZ"
            if cand in tickers:
                return cand
        if t.startswith("BJ") and len(t) >= 8:
            cand = f"{t[2:]}.BJ"
            if cand in tickers:
                return cand
        for x in tickers:
            if str(x).strip() == t:
                return x
        sample = list(tickers)[:3]
        self.logger.warning(f"ticker 无法匹配 usim: {raw!r}（tickers 示例: {sample!r}...）")
        return None

    def _build_index_targets(self, date, date_shares: pd.DataFrame) -> dict:
        """
        信号日 date 的 hold 权重 → 目标 signed 份额（次日价成交，与 get_nextday_stock_info 一致）。
        当日 hold 未出现的标的目标份额记 0（平仓）。
        """
        account = self.trader.get_account(date)
        book_size = self._book_size_for_hold(float(account.capital))
        targets: dict[str, float] = {}
        for _, row in date_shares.iterrows():
            sid0 = row["ticker"]
            sid = self._resolve_ticker(sid0)
            if sid is None:
                continue
            w = float(row["weight"])
            if w == 0.0:
                continue
            stock_info = self.trader.get_nextday_stock_info(date, sid)
            if stock_info is None:
                self.logger.info(f"({date}, {sid}) index target: stock_info is None")
                continue
            cp = stock_info.close_prev
            if cp is None or (isinstance(cp, float) and (np.isnan(cp) or cp <= 0)) or cp <= 0:
                self.logger.warning(f"({date}, {sid}) index target: invalid close_prev={cp}")
                continue
            targets[str(sid)] = book_size * w / float(cp)
        position_dict = {s.stock_id: s for s in account.positions}
        for psid in position_dict.keys():
            k = str(psid)
            if k not in targets:
                targets[k] = 0.0
        return targets

    def calc_maxdd(self, pnls):
        """
        计算最大回撤比率
        pnls: 盈亏比率列表（(capital - init_cash) / init_cash）
        返回：最大回撤比率（负数，表示最大跌幅）
        """
        if len(pnls) == 0:
            self.logger.warning("Empty pnls list")
            return np.nan
        
        # 转换为 numpy 数组并过滤无效值
        pnls = np.array(pnls)
        valid_mask = np.isfinite(pnls)
        if not np.any(valid_mask):
            self.logger.warning("All pnl values are invalid (NaN or inf)")
            return np.nan
        
        pnls = pnls[valid_mask]
        
        if len(pnls) == 0:
            return np.nan
        
        # 计算累积收益率（1 + pnl_ratio）
        cumulative_returns = 1.0 + pnls
        
        # 计算历史最高累积收益率（累积最大值）
        peak = np.maximum.accumulate(cumulative_returns)
        
        # 计算回撤比率：回撤 = (当前累积收益率 - 峰值) / 峰值
        # 或者等价于：回撤 = (当前值 - 峰值) / 峰值，因为都是比率
        with np.errstate(divide='ignore', invalid='ignore'):
            # 计算回撤比率
            drawdown = (cumulative_returns - peak) / peak
        
        # 过滤掉 NaN 和 inf 值
        drawdown = drawdown[np.isfinite(drawdown)]
        
        if len(drawdown) == 0:
            self.logger.warning("No valid drawdown values calculated")
            return np.nan
        
        # 计算最大回撤（最小值为最大回撤，因为回撤通常是负数）
        max_drawdown = drawdown.min()

        self.logger.debug(f"最大回撤比率: {max_drawdown}")
        return max_drawdown

    def _summary_line(self, msg: str) -> None:
        """写入日志；若 summary_to_stdout（如指定 --log）则同步打印到标准输出。"""
        self.logger.info(msg)
        if getattr(self, "summary_to_stdout", False):
            print(msg)

    def _print_backtest_style_summary(
        self,
        init_cash: float,
        processed_dates: list,
        capitals: list,
        fee_dailies: list,
    ) -> None:
        """与 backtest/backtest.py 中单段输出格式对齐（Portfolio + Order）。"""
        if len(capitals) == 0:
            return
        final_capital = float(capitals[-1])
        total_return = (final_capital - init_cash) / init_cash if init_cash > 0 else 0.0
        max_dd = _max_drawdown_from_capitals(capitals)
        trading_days = len(capitals)
        total_fee = float(sum(fee_dailies)) if fee_dailies else 0.0
        cost_ratio_pct = total_fee / init_cash * 100 if init_cash > 0 else 0.0

        def _block(seg_label: str = ""):
            self._summary_line("")
            self._summary_line("=" * 50)
            self._summary_line(f"Portfolio Analysis (trader){seg_label}")
            self._summary_line("=" * 50)
            self._summary_line(f"  总收益率(扣费后): {total_return * 100:.2f}%")
            self._summary_line(f"  最大回撤: {max_dd * 100:.2f}%")
            self._summary_line(f"  交易天数: {trading_days}")
            self._summary_line(f"  最终资产: {final_capital:,.0f}")
            self._summary_line("")
            self._summary_line("=" * 50)
            self._summary_line(f"Order Analysis (trader){seg_label}")
            self._summary_line("=" * 50)
            if self.index_mode:
                self._summary_line(f"  累计交易成本(估算): {total_fee:,.2f}")
                self._summary_line(f"  成本占初始资金: {cost_ratio_pct:.2f}%")
            else:
                self._summary_line("  累计换手额: （trader 未汇总，见 qlib 回测）")
                self._summary_line("  累计交易成本: （bid 路径未按日汇总；见 qlib 回测）")
            self._summary_line("  日均换手率: （trader 未统计）")
            self._summary_line("=" * 50)

        _block("")
        segments = _build_trader_segments(
            self.config.start_date, self.config.end_date, self.config.split_date
        )
        if not segments:
            if _normalize_split_dates(self.config.split_date):
                self._summary_line(
                    "  [trader] split_date 已配置但落在 [start_date,end_date] 外或仅一段，"
                    "仅输出整段汇总。"
                )
            return
        self._summary_line(
            f"  按 split_date 切分为 {len(segments)} 段（同一连续模拟账户，段内收益为区间净值变化）"
        )
        all_seg = []
        for seg_start, seg_end in segments:
            mask = [
                seg_start <= int(d) <= seg_end for d in processed_dates
            ]
            sub_cap = [c for c, m in zip(capitals, mask) if m]
            sub_fee = [f for f, m in zip(fee_dailies, mask) if m] if fee_dailies else []
            if len(sub_cap) == 0:
                self._summary_line(f"  [segment {seg_start}-{seg_end}] 无成交日，跳过")
                continue
            ic = float(sub_cap[0])
            fc = float(sub_cap[-1])
            tr = (fc - ic) / ic if ic > 0 else 0.0
            mdd = _max_drawdown_from_capitals(sub_cap)
            tf = float(sum(sub_fee)) if sub_fee else 0.0
            cr = tf / ic * 100 if ic > 0 else 0.0
            all_seg.append(
                {
                    "segment": (seg_start, seg_end),
                    "total_return_pct": tr * 100,
                    "max_drawdown_pct": mdd * 100,
                    "trading_days": len(sub_cap),
                }
            )
            seg_label = f" [{seg_start}-{seg_end}]"
            self._summary_line("")
            self._summary_line("=" * 50)
            self._summary_line(f"Portfolio Analysis (trader){seg_label}")
            self._summary_line("=" * 50)
            self._summary_line(f"  总收益率(扣费后): {tr * 100:.2f}%")
            self._summary_line(f"  最大回撤: {mdd * 100:.2f}%")
            self._summary_line(f"  交易天数: {len(sub_cap)}")
            self._summary_line(f"  最终资产(段末): {fc:,.0f}")
            self._summary_line("")
            self._summary_line("=" * 50)
            self._summary_line(f"Order Analysis (trader){seg_label}")
            self._summary_line("=" * 50)
            if self.index_mode:
                self._summary_line(f"  累计交易成本(估算): {tf:,.2f}")
                self._summary_line(f"  成本占段初资产: {cr:.2f}%")
            else:
                self._summary_line("  累计换手额: （trader 未汇总）")
                self._summary_line("  累计交易成本: （见上）")
            self._summary_line("  日均换手率: （trader 未统计）")
            self._summary_line("=" * 50)
        if all_seg:
            self._summary_line("")
            self._summary_line("=" * 50)
            self._summary_line("各段收益率汇总（同一账户连续模拟，段收益=段初至段末净值变化）")
            self._summary_line("=" * 50)
            for s in all_seg:
                lo, hi = s["segment"]
                self._summary_line(
                    f"  {lo}–{hi}: 总收益 {s['total_return_pct']:.2f}% | "
                    f"最大回撤 {s['max_drawdown_pct']:.2f}% | 交易日 {s['trading_days']}"
                )
            self._summary_line("=" * 50)

    def _resolved_index_benchmarks(self) -> list[str]:
        raw = getattr(self.config, "index_benchmarks", None)
        if raw is not None:
            if isinstance(raw, str):
                return [raw.strip()] if raw.strip() else []
            return [str(x).strip() for x in raw if str(x).strip()]
        if getattr(self.config, "index_mode", False):
            return ["HS300", "ZZ500"]
        return []

    def _benchmark_ts_for_label(self, label: str) -> str:
        """逻辑标签 → 用于匹配 tickers 的 ts 字符串（再经 _resolve_ticker）。"""
        m = getattr(self.config, "index_benchmark_ts_map", None) or {}
        if isinstance(m, dict) and label in m:
            return str(m[label]).strip()
        if label in _DEFAULT_INDEX_BENCHMARK_TS:
            return _DEFAULT_INDEX_BENCHMARK_TS[label]
        return str(label).strip()

    def _benchmark_one(
        self,
        univ,
        close_2d: Optional[np.ndarray],
        label: str,
        date_start: int,
        date_end: int,
        init_cash: float,
    ) -> Tuple[Optional[Tuple[list, list]], str]:
        """
        返回 ( (capitals, dates) 或 None, 说明后缀 )。
        """
        method = (getattr(self.config, "index_benchmark_method", None) or "official_close").strip().lower()
        want_official = method in ("official_close", "official", "close", "spot")

        if want_official and close_2d is not None:
            raw_ts = self._benchmark_ts_for_label(label)
            sid = self._resolve_ticker(raw_ts)
            if sid is not None:
                tickers = [str(x) for x in self.trader.tickers]
                if sid in tickers:
                    j = tickers.index(sid)
                    got = _benchmark_slice_official_close(
                        univ, close_2d, j, date_start, date_end, init_cash
                    )
                    if got:
                        return got, f"official_close[{sid}]"

        got2 = _benchmark_slice_for_date_range(univ, label, date_start, date_end, init_cash)
        if got2:
            suffix = "constituent_weighted(fallback)" if want_official else "constituent_weighted"
            return got2, suffix
        return None, ""

    def _print_index_benchmark_analysis(self, processed_dates: list, init_cash: float) -> None:
        """指数基准：默认官方 close 点位（usim 列）；失败则回退 derive_index_return。"""
        names = self._resolved_index_benchmarks()
        if not names or not processed_dates:
            return
        univ = getattr(self.trader, "univ", None)
        if univ is None:
            return
        d0, d1 = int(processed_dates[0]), int(processed_dates[-1])
        method = (getattr(self.config, "index_benchmark_method", None) or "official_close").strip().lower()
        close_2d = None
        try:
            close_2d = np.asarray(univ.load("BaseData/close.npy"), dtype=float)
        except Exception:
            close_2d = None

        self._summary_line("")
        self._summary_line("=" * 50)
        self._summary_line("Index benchmark")
        self._summary_line("=" * 50)
        self._summary_line(
            f"  区间（univ 日历截断）: {d0} – {d1}；"
            f"方法配置: index_benchmark_method={method or 'official_close'} "
            f"（官方列缺失时自动回退成分加权 ret）"
        )
        for name in names:
            got, src = self._benchmark_one(univ, close_2d, name, d0, d1, init_cash)
            if not got:
                self._summary_line(
                    f"  [{name}] 无法计算（无官方 close 列且无 {name}/weight.npy×ret），跳过"
                )
                continue
            capitals, _sub_dates = got
            if len(capitals) < 2:
                continue
            ic = float(capitals[0])
            fc = float(capitals[-1])
            tr = (fc - ic) / ic if ic > 0 else 0.0
            mdd = _max_drawdown_from_capitals(capitals)
            n_day = len(capitals) if "official_close" in src else max(0, len(capitals) - 1)
            self._summary_line(
                f"  [{name}] 总收益率: {tr * 100:.2f}% | 最大回撤: {mdd * 100:.2f}% | "
                f"交易日 {n_day} | {src}"
            )
        segments = _build_trader_segments(
            self.config.start_date, self.config.end_date, self.config.split_date
        )
        if segments and len(segments) > 1:
            self._summary_line("")
            self._summary_line("  各段指数基准（日历子区间）")
            for seg_start, seg_end in segments:
                self._summary_line(f"  --- {seg_start}–{seg_end} ---")
                for name in names:
                    got, src = self._benchmark_one(univ, close_2d, name, seg_start, seg_end, init_cash)
                    if not got:
                        self._summary_line(f"    [{name}] 跳过")
                        continue
                    capitals, _ = got
                    if len(capitals) < 2:
                        continue
                    ic = float(capitals[0])
                    fc = float(capitals[-1])
                    tr = (fc - ic) / ic if ic > 0 else 0.0
                    mdd = _max_drawdown_from_capitals(capitals)
                    n_day = len(capitals) if "official_close" in src else max(0, len(capitals) - 1)
                    self._summary_line(
                        f"    [{name}] 总收益 {tr * 100:.2f}% | 最大回撤 {mdd * 100:.2f}% | "
                        f"交易日 {n_day} | {src}"
                    )
        self._summary_line("=" * 50)

    def process(self):
        pnls = []
        earned_num = []
        lost_num = []
        earned_ratio = []
        processed_dates = []
        capitals = []
        fee_dailies = []
        
        # Get unique dates and sort them
        dates = sorted(self.shares_df['index'].unique())
        
        for date in dates:
            if self.config.start_date is not None and date < self.config.start_date:
                continue
#            self.trader.print_account()
            # Filter shares data for this date
            date_shares = self.shares_df[self.shares_df['index'] == date].copy()
            
            # Filter out zero and NaN values（指数多空保留负权重）
            if 'shares' in date_shares.columns:
                date_shares = date_shares[date_shares['shares'].notna() & (date_shares['shares'] > 0)]
            elif 'weight' in date_shares.columns:
                if self.index_mode:
                    date_shares = date_shares[date_shares['weight'].notna() & (date_shares['weight'] != 0)]
                else:
                    date_shares = date_shares[date_shares['weight'].notna() & (date_shares['weight'] > 0)]
            
            if len(date_shares) == 0:
                self.logger.info(f'No valid shares data for date {date}.')
                continue

            if self.index_mode:
                # 调仓前净值（上一日收盘后 update_account 结果），用于 [index_nav_recon] 全日 delta_nav
                prev_capital = self.trader.account.capital
                targets = self._build_index_targets(date, date_shares)
                if not targets:
                    self.logger.info(f'index targets empty for {date}.')
                    continue
                self.logger.info(
                    f"index_mode {date}: n_targets={len(targets)} sample={list(targets.keys())[:5]}"
                )
                if self.config.end_date is not None and date >= self.config.end_date:
                    break
                self.trader.rebalance_to_targets(date, targets)
            else:
                bid_info_list = self.get_bid_infos(date, date_shares)
                if len(bid_info_list) == 0:
                    self.logger.info(f'bid_info_list is empty.')
                    continue
                self.print_bid_info(bid_info_list, date)
                if self.config.end_date is not None and date >= self.config.end_date:
                    break
                self.trader.bid(date, bid_info_list)

            account = self.trader.update_account(date)
            self.trader.print_account()
            # 计算 pnl 比率：(capital - init_cash) / init_cash
            if account.init_cash > 0:
                pnl_ratio = (account.capital - account.init_cash) / account.init_cash
            else:
                pnl_ratio = 0.0
                self.logger.warning(f'init_cash is {account.init_cash}, cannot calculate pnl ratio')
            if self.index_mode:
                self.logger.info(
                    f"[index_pnl] date={date} capital={account.capital:,.2f} "
                    f"pnl_ratio={pnl_ratio:.6f} ({pnl_ratio*100:.4f}%) cash={account.cash:,.2f} n_pos={len(account.positions)}"
                )
                tr = getattr(self.trader, "last_index_trade_recon", None) or {}
                sr = float(tr.get("sum_realized_pnl", 0.0) or 0.0)
                ft = float(tr.get("fee_total", 0.0) or 0.0)
                smf = float(tr.get("spread_minus_fees", sr - ft))
                delta_nav = float(account.capital) - float(prev_capital)
                residual = delta_nav - smf
                self.logger.info(
                    f"[index_nav_recon] date={date} nav_prev={prev_capital:,.2f} nav_after={account.capital:,.2f} "
                    f"delta_nav={delta_nav:,.2f} sum_realized_pnl={sr:,.2f} fee_total={ft:,.2f} "
                    f"spread_minus_fees={smf:,.2f} delta_nav_minus_spread_minus_fees={residual:,.2f} "
                    f"(delta_nav=全日净值变动含首屏MTM+成交+再估值；spread_minus_fees≈配对价差−成交层费用；残差主要为持仓市值变动等)"
                )
            processed_dates.append(int(date))
            capitals.append(float(account.capital))
            if self.index_mode:
                tr = getattr(self.trader, "last_index_trade_recon", None) or {}
                fee_dailies.append(float(tr.get("fee_total", 0.0) or 0.0))
            else:
                fee_dailies.append(0.0)
            # 检查 pnl 是否为有效值
            if not (np.isnan(pnl_ratio) or np.isinf(pnl_ratio)):
                pnls.append(pnl_ratio)
            else:
                self.logger.warning(f'Invalid pnl ratio value {pnl_ratio} for date {date}, skipping')
                pnls.append(np.nan)
            earned_num.append(account.earned_num)
            lost_num.append(account.lost_num)
            earned_ratio.append(account.earned_num/(account.earned_num + account.lost_num + 0.00001))

        if len(pnls) > 0:
            pnls_arr = np.array(pnls, dtype=float)
            valid_pnls = pnls_arr[np.isfinite(pnls_arr)].tolist()
            maxdd = self.calc_maxdd(valid_pnls) if len(valid_pnls) > 0 else np.nan
            maxdd_cap = _max_drawdown_from_capitals(capitals) if capitals else np.nan
            p0, p1 = (pnls[0], pnls[-1]) if pnls else (None, None)
            self.logger.info(
                f"pnl: len={len(pnls)} first={p0} last={p1} "
                f"maxdd(pnl_seq)={maxdd} maxdd(nav)={maxdd_cap}"
            )
            self.logger.info(
                f"earned_num 末值={earned_num[-1] if earned_num else 0} "
                f"lost_num 末值={lost_num[-1] if lost_num else 0} "
                f"(按日序列长度={len(earned_num)}，详见上文说明)"
            )
            if self.index_mode:
                self.logger.info(
                    "说明: earned_num / earned_ratio 在 index_mode 下恒为 0 —— "
                    "该统计仅在股票 bid 路径的 sell_positions（单笔卖出相对成本价）中累加；"
                    "指数调仓走 rebalance_to_targets，不经过上述逻辑。"
                )
            self._print_backtest_style_summary(
                float(self.config.init_cash),
                processed_dates,
                capitals,
                fee_dailies,
            )
            self._print_index_benchmark_analysis(
                processed_dates,
                float(self.config.init_cash),
            )


def cmd_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type = str, required = True)
    parser.add_argument('-l', '--log', type = str, required = False)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = cmd_parser()
    with open(args.config) as f:
        import yaml
        config = yaml.load(f, Loader = yaml.FullLoader)
        
        # 指定 --log：全部日志仅写文件；最终 Portfolio/Order 汇总由 _summary_line 额外打印到 stdout
        if args.log:
            log_dir = os.path.dirname(args.log)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
            
            logger = logging.getLogger()
            logger.setLevel(logging.DEBUG)
            logger.handlers.clear()
            formatter = logging.Formatter(
                '%(asctime)s | %(thread)d | %(levelname)s | %(module)s | %(lineno)d | %(message)s'
            )
            file_handler = logging.FileHandler(args.log, mode='w')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            config['summary_to_stdout'] = True
        else:
            logger = get_logger(f'./logs/hold_analysis.log')
        
        analysis = HoldAnalysis(**config, logger = logger)
        analysis.process()

