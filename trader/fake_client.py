import os
import sys
import numpy as np
import pandas as pd
import math
import dataclasses
import copy
from dataclasses import dataclass, field, asdict
import argparse
from datetime import datetime, timedelta
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

sys.path.append(parent_dir)
sys.path.insert(0, ".")

from config.log_utils import get_logger
from sig2hold.utils.utils import Namespace
from pearson.meta.meta import SimpleDailyUniv


class BidInfo:
    def __init__(self):
        self.bid_price = None
        self.stock_id = None
        self.bid_type = 0   # 0 - buy; 1 - sell
        self.bid_shares = 0
        self.weight = 0


class StockInfo:
    def __init__(self):
        self.high = 0
        self.low = 0
        self.close = 0
        self.open = 0
        self.close_prev = 0
        self.vwap = 0  # 成交量加权平均价
        self.volume = 0
        self.tvr = 0
        self.is_tradable = False
        self.can_buy = False  # 是否可以买入
        self.can_sell = False  # 是否可以卖出
    
    def set_field(self, field, value):
        """Set a field value dynamically"""
        if hasattr(self, field):
            setattr(self, field, value)
        else:
            setattr(self, field, value)


class FakeBidStatus:
    def __init__(self, stock_id, transact_shares, transact_price):
        self.stock_id = stock_id
        self.transact_shares = transact_shares
        self.transact_price = transact_price

    def __str__(self):
        st = '\n stock_id:' + str(self.stock_id) + \
            '\n transact_shares:' + str(self.transact_shares) + \
            '\n transact_price:' + str(self.transact_price)
  

class FakePosition:
    def __init__(self, stock_id, cost_price, latest_price, share, tradable_share):
        self.stock_id = stock_id
        self.cost_price = cost_price
        self.latest_price = latest_price
        self.share = share
        self.tradable_share = tradable_share
    
    def __str__(self):
        st = '\n stock_id:' + str(self.stock_id) + \
            '\n cost_price:' +  str(self.cost_price) + \
            '\n latest_price:' +  str(self.latest_price) + \
            '\n share:' + str(self.share) + \
            '\n tradable_share:' + str(self.tradable_share)

        return st


class FakeAccount:
    def __init__(self, init_cash = 1000000):
        self.init_cash = init_cash
        self.capital = init_cash
        self.cash = init_cash
        self.available_cash = init_cash
        self.pnl = 0
        self.return_rate = 0
        self.total_trade  = 0
        self.daily_total_trade = []
        self.daily_capital = []
        self.is_alive = True
        self.reason = ""
        self.positions = []
        self.req_success = True
        self.lost_num = 0
        self.earned_num = 0


class FakeClient:

    @dataclasses.dataclass
    class Config:
        init_cash: float
        upath: str
        start_date: int 
        end_date: int
        fields: dict = dataclasses.field(default_factory = dict)
        sell_tax: float = 0 #0.0005
        trade_fee: float = 0 #0.0002
        # 指数多空：允许负权重→负持仓；调仓用连续份额、不按 A 股 100 手；涨跌停限制放宽
        index_mode: bool = False
        buy_price: str = "open"
        sell_price: str = "open"


    def __init__(self, **config):
        logger = None
        if 'logger' in config:
            logger = config['logger']

        self.init_logger(logger)

        filtered_config = self.filter_params(self.Config, config)
        self.config = self.Config(**filtered_config)

        self.account = FakeAccount(self.config.init_cash)
        self.index_mode = bool(getattr(self.config, "index_mode", False))
        
        self.univ = SimpleDailyUniv(self.config.upath, start_date = self.config.start_date, end_date = self.config.end_date)
        
        self.dates = self.univ.dates.tolist()
        self.tickers = self.univ.tickers.tolist()

        self.udata = self.load_udata()
        
        self.current_date = None
        
        self.trade_info = []
        # index_mode：最近一次 print_trade_info 的对账汇总，供 trader 打 [index_nav_recon]
        self.last_index_trade_recon = None


    def init_logger(self, logger):
        if logger == None:
            class_name = type(self).__name__
            self.logger = get_logger(f'./{class_name}.log')
        else:
            self.logger = logger


    def filter_params(self, data_class, data):
        fields = data_class.__dataclass_fields__.keys()
        return {k:v for k, v in data.items() if k in fields}


    def load_udata(self):
        close = self.univ.load('BaseData/close.npy')
        close_prev = self.univ.load('BaseData/close_prev.npy')
        open = self.univ.load('BaseData/open.npy')

        valid = self.univ.get_valid()
        close_open_ret  = self.univ.load('next/close_open_ret.npy')
        
        # 加载成交额和成交量用于计算 VWAP
        # VWAP = amount * 1000 / (vol * 100) = amount * 10 / vol
        try:
            amount = self.univ.load('BaseData/amount.npy')
            vol = self.univ.load('BaseData/vol.npy')
            # 计算 VWAP: vwap = amount * 1000 / (vol * 100) = amount * 10 / vol
            # 避免除零错误
            vwap = np.zeros_like(amount)
            mask = vol > 0
            vwap[mask] = amount[mask] * 10.0 / vol[mask]
            vwap[~mask] = np.nan
        except Exception as e:
            self.logger.warning(f'Failed to load VWAP data (amount/vol): {e}, VWAP will not be available')
            vwap = None
        
        udata = Namespace(
                close = close,
                close_prev = close_prev,
                open = open,
                valid = valid,
                close_open_ret = close_open_ret,
                vwap = vwap,
            )
        
        return udata


    def load_field(self, field, folder_path, udata = None):
        # 尝试加载已存在的数据
        if udata is None:
            udata = {}
            for date_idx, date in enumerate(self.dates):
                if int(date) >= self.config.start_date and int(date) <= self.config.end_date:
                    udata[date] = {}
                    for idx, ticker in enumerate(self.tickers):
                        udata[date][ticker] = StockInfo()

        base = self.config.upath.rstrip('/\\')
        field_file = os.path.join(base, *folder_path.split('/'), f'{field}.npy')
        if os.path.exists(field_file):
            loaded_data = np.load(field_file, allow_pickle=True)
            self.logger.info(f'loaded_data for {field} shape = {loaded_data.shape}')
            self.logger.info(f'len(tickers) = {len(self.tickers)}, len(self.dates) = {len(self.dates)}')
            for date_idx, date in enumerate(self.dates):
                if int(date) >= self.config.start_date and int(date) <= self.config.end_date:
                    for idx, ticker in enumerate(self.tickers):
                        udata[date][ticker].set_field(field,  loaded_data[date_idx, idx])
        return udata 


    def get_account(self, date):
        self.update_account(date)
        return self.account


    def print_account(self):
        account = self.account
        self.logger.debug(f'\n[+] ---------------------------------------- {self.current_date}')
        self.logger.debug(f'    req_success = {account.req_success}') # # 请求是否成功，True or False
        self.logger.debug(f'    capital = {account.capital}') # 当前总资产
        self.logger.debug(f'    cash = {account.cash}') # 总现金
        self.logger.debug(f'    available_cash = {account.available_cash}') # 可用现金
        self.logger.debug(f'    pnl = {account.pnl}') # 盈亏金额
        self.logger.debug(f'    earned_num = {account.earned_num}') # 盈次数
        self.logger.debug(f'    lost_num = {account.lost_num}') # 亏损次数
        self.logger.debug(f'    return_rate = {account.return_rate}') # 收益率
        self.logger.debug(f'    total_trade = {account.total_trade}') # 当前天的总交易金额, 每天在ti == 33的时候会清0
        self.logger.debug(f'    daily_capital = {account.daily_capital}') # 过去每天的总资产余额
        self.logger.debug(f'    daily_total_trade = {account.daily_total_trade}') # 过去每天的总交易金额
        self.logger.debug(f'    is_alive = {account.is_alive}') # 是否爆仓， 如果爆仓，程序直接终止
        self.logger.debug(f'    reason = {account.reason}') # 爆仓原因
        self.logger.debug(f'    positions = {len(account.positions)}') # 仓位信息, 包括每个持仓股票id，市场id，股数，可交易股数，成本价，最新价格
        info = []
        for i, position in enumerate(account.positions):
            info.append([position.stock_id, position.cost_price, position.latest_price, position.share, position.tradable_share, self.current_date])
        info = pd.DataFrame(info, columns = ['stock_id', 'cost_price', 'latest_price', 'share', 'tradable_share', 'current_date'])
        # 浮动盈亏：多头与空头均适用；(P-cost)*q，q<0 为空头
        unreal = (info['latest_price'] - info['cost_price']) * info['share']
        info['unrealized'] = unreal.fillna(0.0)
        info['unrealized'] = info['unrealized'].where(info['unrealized'].abs() >= 1e-6, 0.0)
        info['value'] = info['latest_price'] * info['share']
        info['weight'] = info['value'] / account.capital if account.capital > 0 else 0
        if self.index_mode:
            info['ls'] = np.where(info['share'] >= 0, 'L', 'S')
        self.logger.debug(f' positions = \n{info}')
    
    def update_account(self, date):
        # 同一自然日可多次调用（如 _build_index_targets 与调仓后各一次）；调仓后必须重算 capital，不可提前 return
        self.current_date = date
        position_dict = {s.stock_id:s for s in self.account.positions}
        capital = 0
        for stock_id in position_dict.keys():
            stock_info = self.get_nextday_stock_info(date, stock_id)
            if stock_info is None:
                self.logger.info(f'{stock_id} has no stock_info')
                continue
            sh = position_dict[stock_id].share
            position_dict[stock_id].tradable_share = (
                abs(float(sh)) if self.index_mode else sh
            )
            if not math.isnan(stock_info.close) and stock_info.close > 0:
                position_dict[stock_id].latest_price = stock_info.close
#                self.logger.info(f'update ({date}, {stock_id}) lasted price to {stock_info.close}')
            else:
                # If close price is invalid, use previous latest_price or cost_price as fallback
                if math.isnan(position_dict[stock_id].latest_price) or position_dict[stock_id].latest_price <= 0:
                    # Use cost_price as fallback, but check if it's valid
                    if not math.isnan(position_dict[stock_id].cost_price) and position_dict[stock_id].cost_price > 0:
                        position_dict[stock_id].latest_price = position_dict[stock_id].cost_price
                        self.logger.warning(f'{date} {stock_id} close price is invalid, using cost_price {position_dict[stock_id].cost_price} as latest_price')
                    else:
                        # If cost_price is also invalid, use 0 (will be excluded from capital calculation)
                        position_dict[stock_id].latest_price = 0
                        self.logger.warning(f'{date} {stock_id} both close_price and cost_price are invalid, setting latest_price to 0')
            
            # Only add to capital if latest_price is valid
            if not math.isnan(position_dict[stock_id].latest_price) and position_dict[stock_id].latest_price > 0:
                capital += position_dict[stock_id].latest_price * position_dict[stock_id].share
            else:
                self.logger.warning(f'{date} {stock_id} latest_price is invalid ({position_dict[stock_id].latest_price}), excluding from capital calculation')
        capital += self.account.cash
        # Ensure capital is valid
        if math.isnan(capital) or math.isinf(capital):
            self.logger.error(f'{date} Invalid capital value: {capital}, using previous capital')
            capital = self.account.capital if hasattr(self.account, 'capital') and not math.isnan(self.account.capital) else self.account.init_cash
        
        self.account.capital = capital
        if self.account.init_cash > 0:
            self.account.return_rate = capital * 1.0 / self.account.init_cash - 1.0
        else:
            self.account.return_rate = 0.0
            self.logger.warning(f'init_cash is {self.account.init_cash}, cannot calculate return_rate')
        self.account.pnl = capital - self.account.init_cash
#        self.print_account('after update resp user.')
        return self.account


    def get_nextday_stock_info(self, date, stock_id):
        try:
            date_id = self.dates.index(date)
        except ValueError:
            self.logger.warning(f'Date {date} not found in dates list')
            return None
        if date_id + 1 >= len(self.dates):
            return None
        try:
            ticker_id = self.tickers.index(stock_id)
        except ValueError:
            self.logger.warning(f'Stock {stock_id} not found in tickers list')
            return None
        stock_info = StockInfo()
        stock_info.stock_id = stock_id
        stock_info.open = self.udata.open[date_id + 1, ticker_id]
        stock_info.close = self.udata.close[date_id + 1, ticker_id]
        stock_info.close_prev = self.udata.close_prev[date_id + 1, ticker_id]
        
        # 设置第二天的 VWAP（如果可用）
        if self.udata.vwap is not None:
            stock_info.vwap = self.udata.vwap[date_id + 1, ticker_id]
        else:
            stock_info.vwap = np.nan

        # 因为valid, close_open_ret都是第二天的，所有不需要shift 1天
        base_tradable = (self.udata.valid[date_id, ticker_id] == 1)
        close_open_ret = self.udata.close_open_ret[date_id, ticker_id]
        
        # 指数回测：不按个股涨跌停限制；且指数/ETF 列在 ALLEF valid 里常为 0（非普通股票），
        # 若仍用 base_tradable 会几乎无法成交 → 现金占比接近 100%。指数模式仅按价格是否有效决定可交易性。
        if getattr(self, "index_mode", False):
            o = float(stock_info.open)
            cp = float(stock_info.close_prev) if stock_info.close_prev is not None else np.nan
            price_ok = (
                np.isfinite(o)
                and o > 0
                and np.isfinite(cp)
                and cp > 0
            )
            stock_info.can_buy = price_ok
            stock_info.can_sell = price_ok
            stock_info.is_tradable = price_ok
            if price_ok and not base_tradable:
                self.logger.debug(
                    f"{date} {stock_id} index_mode: override valid=0, trade on price only"
                )
        elif close_open_ret > 0.095:  # 涨停
            stock_info.can_buy = False
            stock_info.can_sell = base_tradable  # 涨停时可以卖出
            stock_info.is_tradable = stock_info.can_sell  # 保持兼容性
#            self.logger.debug(f'{date} {stock_id} limit up (close_open_ret={close_open_ret:.4f}), can_sell={stock_info.can_sell}')
        elif close_open_ret < -0.095:  # 跌停
            stock_info.can_buy = base_tradable  # 跌停时可以买入
            stock_info.can_sell = False
            stock_info.is_tradable = stock_info.can_buy  # 保持兼容性
#            self.logger.debug(f'{date} {stock_id} limit down (close_open_ret={close_open_ret:.4f}), can_buy={stock_info.can_buy}')
        else:  # 正常情况
            stock_info.can_buy = base_tradable
            stock_info.can_sell = base_tradable
            stock_info.is_tradable = base_tradable
#        if self.udata.closereturn[date_id - 1, ticker_id] > 0.095 or self.udata.closereturn[date_id - 1, ticker_id] < -0.095:
#            stock_info.is_tradable = False
        return stock_info


    def print_trade_info(self, date):
        cols = (
            ['stock_id', 'buy_price', 'sell_price', 'shares', 'realized_pnl']
            if self.index_mode
            else ['stock_id', 'buy_price', 'sell_price', 'shares']
        )
        trade_info = pd.DataFrame(self.trade_info, columns=cols)
        if self.index_mode:
            if trade_info.empty:
                self.last_index_trade_recon = {
                    'date': date,
                    'sum_realized_pnl': 0.0,
                    'fee_buy': 0.0,
                    'fee_sell': 0.0,
                    'fee_total': 0.0,
                    'spread_minus_fees': 0.0,
                }
                self.logger.info(
                    f"[index_trade_recon] date={date} (no fills) sum_realized_pnl=0 fee_total=0"
                )
                self.trade_info = []
                return
            # shares 为带符号成交量：>0 买入，<0 卖出（含卖开空）
            ep = trade_info['sell_price'].fillna(trade_info['buy_price'])
            trade_info['exec_price'] = ep
            trade_info['notional'] = np.abs(trade_info['shares']) * ep
            trade_info['side'] = np.where(trade_info['shares'] > 0, 'buy', 'sell')
            trade_info['date'] = date
            # realized_pnl：配对平仓的价差盈亏（不含手续费；手续费已反映在 cash 里）
            self.logger.info(f'trade_info (index_mode) = \n{trade_info}')
            tf = float(self.config.trade_fee)
            st = float(self.config.sell_tax)
            is_buy = trade_info['shares'] > 0
            n = trade_info['notional'].astype(float)
            sum_realized = float(trade_info['realized_pnl'].sum())
            fee_buy = float(n[is_buy].sum() * tf)
            fee_sell = float(n[~is_buy].sum() * (tf + st))
            fee_total = fee_buy + fee_sell
            self.last_index_trade_recon = {
                'date': date,
                'sum_realized_pnl': sum_realized,
                'fee_buy': fee_buy,
                'fee_sell': fee_sell,
                'fee_total': fee_total,
                'spread_minus_layer_fees': sum_realized - fee_total,
            }
            self.logger.info(
                f"[index_trade_recon] date={date} sum_realized_pnl={sum_realized:,.2f} "
                f"fee_buy={fee_buy:,.2f} fee_sell={fee_sell:,.2f} fee_total={fee_total:,.2f} "
                f"spread_minus_fees={sum_realized - fee_total:,.2f} "
                f"(价差配对盈亏 − 当日成交层费用；不含持仓市值变动)"
            )
        else:
            trade_info['trade_status'] = (trade_info['sell_price'] - trade_info['buy_price']) * trade_info['shares']
            trade_info['date'] = date
            self.logger.info(f'trade_info = \n{trade_info}')
        self.trade_info = []
        return

    def _pick_exec_price(self, stock_info: StockInfo, is_buy: bool) -> float:
        use = self.config.buy_price if is_buy else self.config.sell_price
        if use == "vwap" and self.udata.vwap is not None:
            vx = float(stock_info.vwap)
            if not (np.isnan(vx) or vx <= 0):
                return vx
            return float(stock_info.open)
        return float(stock_info.open)

    def _index_apply_delta(
        self,
        stock_id: str,
        delta: float,
        stock_info: StockInfo,
        position_dict: dict,
    ) -> None:
        """delta>0 买入 delta 份；delta<0 卖出 |delta| 份（可开空）。
        维护多头/空头加权均价；realized_pnl 为配对平仓的价差盈亏（不含费）。"""
        if abs(delta) < 1e-12:
            return
        cur = position_dict.get(stock_id)
        cur_sh = float(cur.share) if cur else 0.0
        cur_cost = float(cur.cost_price) if cur else 0.0
        realized = 0.0
        new_sh = cur_sh + delta
        new_cost = 0.0

        if delta > 0:
            if not stock_info.can_buy:
                self.logger.debug(f"{stock_id} index buy skipped (can_buy=False)")
                return
            price = self._pick_exec_price(stock_info, True)
            if np.isnan(price) or price <= 0:
                return
            cost_cash = delta * price * (1.0 + self.config.trade_fee)
            if cost_cash > self.account.available_cash + 1e-6:
                self.logger.warning(
                    f"index buy skip {stock_id}: need {cost_cash:.2f}, available_cash={self.account.available_cash:.2f}"
                )
                return
            self.account.available_cash -= cost_cash
            self.account.cash -= cost_cash

            if cur_sh < 0:
                # 回补空头：配对已实现 = (卖开均价 - 回补价) * 回补量
                cover = min(delta, abs(cur_sh))
                realized += (cur_cost - price) * cover
                new_sh = cur_sh + delta
                if new_sh > 0:
                    new_cost = price  # 空头平净后多头，仅余多头按成交价
                elif new_sh < 0:
                    new_cost = cur_cost  # 部分回补，空头均价不变
                else:
                    new_cost = 0.0
            else:
                # 开多 / 加多
                realized = 0.0
                new_sh = cur_sh + delta
                if cur_sh <= 1e-12:
                    new_cost = price
                else:
                    new_cost = (cur_cost * cur_sh + price * delta) / new_sh

            self.trade_info.append([stock_id, price, np.nan, delta, realized])
        else:
            vol = -delta
            if not stock_info.can_sell:
                self.logger.debug(f"{stock_id} index sell skipped (can_sell=False)")
                return
            price = self._pick_exec_price(stock_info, False)
            if np.isnan(price) or price <= 0:
                return
            proceeds = vol * price * (1.0 - self.config.trade_fee - self.config.sell_tax)
            self.account.available_cash += proceeds
            self.account.cash += proceeds

            if cur_sh > 0:
                # 平多 / 先平多再翻空
                close_long = min(vol, cur_sh)
                realized += (price - cur_cost) * close_long
                new_sh = cur_sh - vol
                if new_sh > 1e-12:
                    new_cost = cur_cost  # 部分卖出，多头均价不变
                elif new_sh < -1e-12:
                    # 翻空：新开空头按卖价记均价
                    new_cost = price
                else:
                    new_cost = 0.0
            else:
                # 开空 / 加空
                realized = 0.0
                new_sh = cur_sh + delta
                if cur_sh >= -1e-12:
                    new_cost = price
                else:
                    abs_old = abs(cur_sh)
                    new_cost = (abs_old * cur_cost + vol * price) / (abs_old + vol)

            self.trade_info.append([stock_id, np.nan, price, -vol, realized])

        if abs(new_sh) < 1e-9:
            position_dict.pop(stock_id, None)
        else:
            position_dict[stock_id] = FakePosition(
                stock_id,
                new_cost,
                price,
                float(new_sh),
                abs(float(new_sh)),
            )

    def rebalance_to_targets(self, date, targets: dict) -> None:
        """
        index_mode：按目标 signed 份额调仓；先卖后买，缓解现金约束。
        targets: stock_id -> float（负=空头目标份额）
        """
        if not self.index_mode:
            self.logger.warning("rebalance_to_targets 仅在 index_mode=True 时使用")
            return
        position_dict = {s.stock_id: s for s in self.account.positions}

        def _cur_sh(sid: str) -> float:
            p = position_dict.get(sid)
            return float(p.share) if p else 0.0

        all_ids = set(str(k) for k in targets.keys()) | set(position_dict.keys())
        deltas: list[tuple[str, float]] = []
        for sid in all_ids:
            tg = float(targets.get(sid, 0.0))
            d = tg - _cur_sh(sid)
            if abs(d) > 1e-12:
                deltas.append((sid, d))
        # 先执行卖（delta<0），再买（delta>0）
        deltas.sort(key=lambda x: x[1] > 0)
        for sid, d in deltas:
            si = self.get_nextday_stock_info(date, sid)
            if si is None:
                self.logger.info(f"({date}, {sid}) index rebalance: no stock_info")
                continue
            self._index_apply_delta(sid, d, si, position_dict)
        self.account.positions = [p for p in position_dict.values() if abs(float(p.share)) > 1e-9]
        self.print_trade_info(date)

    def bid(self, date, bid_info_list):
        # 今天计算出来的bid_unit, 需要明天的开盘才能bid
        bid_status = []
        for bid_info in bid_info_list:
            stock_info = self.get_nextday_stock_info(date, bid_info.stock_id)
            if stock_info is None:
                self.logger.debug(f'stock id = {bid_info.stock_id} has no stock_info.')
                continue
            
            # 根据交易类型检查是否可交易
            # bid_type: 0 - buy, 1 - sell
            if bid_info.bid_type == 0:  # 买入
                if not stock_info.can_buy:
                    self.logger.debug(f'{date} stock id = {bid_info.stock_id} cannot buy (can_buy={stock_info.can_buy}).')
                    continue
            elif bid_info.bid_type == 1:  # 卖出
                if not stock_info.can_sell:
                    self.logger.debug(f'{date} stock id = {bid_info.stock_id} cannot sell (can_sell={stock_info.can_sell}).')
                    continue
            else:
                self.logger.warning(f'{date} stock id = {bid_info.stock_id} unknown bid_type = {bid_info.bid_type}')
                continue
            if np.isnan(bid_info.bid_price):
                self.logger.debug(f'{date} stock id = {bid_info.stock_id} bid_price is nan.')
                continue

            if bid_info.bid_type == 0:
                transact_shares, transact_price = self.fake_transact(bid_info.bid_shares, bid_info.bid_price)
                bid_unit = FakeBidStatus(bid_info.stock_id, transact_shares, transact_price)
                st = self.update_positions(bid_unit, bid_info.bid_type)
                if st:
                    bid_status.append(bid_unit) 
            elif bid_info.bid_type == 1:
                transact_shares, transact_price = self.fake_transact(bid_info.bid_shares, bid_info.bid_price)
                bid_unit = FakeBidStatus(bid_info.stock_id, transact_shares, transact_price)
                st = self.update_positions(bid_unit, bid_info.bid_type)
                if st:
                    bid_status.append(bid_unit) 
            else:
                continue
        self.print_trade_info(date)
        return bid_status


    #用实际模拟估算
    def fake_transact(self, bid_shares, bid_price):
        return bid_shares, bid_price


    def sell_positions(self, bid_unit, position_dict):
        if bid_unit.stock_id not in position_dict.keys():
            self.logger.warning(f'can not sell -- stock_id = {bid_unit.stock_id} is not in positions.')
            return False
        if bid_unit.transact_shares > position_dict[bid_unit.stock_id].tradable_share:
            self.logger.warning(f'can not sell -- stock_id = {bid_unit.stock_id} transact shares = {bid_unit.transact_shares}, tradable shares = {position_dict[bid_unit.stock_id].tradable_share}.')
            return False
        cost_price = position_dict[bid_unit.stock_id].cost_price
        diff_price = bid_unit.transact_price - cost_price
        if diff_price < 0:
            self.account.lost_num += 1
            self.trade_info.append([bid_unit.stock_id, cost_price, bid_unit.transact_price, bid_unit.transact_shares])
        else:
            self.account.earned_num += 1
            self.trade_info.append([bid_unit.stock_id, cost_price, bid_unit.transact_price, bid_unit.transact_shares])
        position_dict[bid_unit.stock_id].share -= bid_unit.transact_shares
        if position_dict[bid_unit.stock_id].share <= 0: #清仓
#            self.logger.info(f'stock_id = {bid_unit.stock_id} is selled out.')
            del position_dict[bid_unit.stock_id]
        else:
            position_dict[bid_unit.stock_id].tradable_share -= bid_unit.transact_shares
            position_dict[bid_unit.stock_id].latest_price = bid_unit.transact_price
        trade_cost = bid_unit.transact_price * bid_unit.transact_shares * (self.config.sell_tax + self.config.trade_fee)
        self.account.available_cash += bid_unit.transact_price * bid_unit.transact_shares - trade_cost
        self.account.cash += bid_unit.transact_price * bid_unit.transact_shares - trade_cost
#        self.logger.info(f'available_cash = {self.account.available_cash}')
        return True


    def buy_positions(self, bid_unit, position_dict):
        cost_cash = bid_unit.transact_price * bid_unit.transact_shares
        if cost_cash > self.account.available_cash:
            self.logger.warning(f'can not buy -- stock_id = {bid_unit.stock_id}, cost_cash = {cost_cash}, available_cash = {self.account.available_cash}')
            return False
        share = bid_unit.transact_shares
        tradable_share = bid_unit.transact_shares
        position = FakePosition(bid_unit.stock_id, bid_unit.transact_price, bid_unit.transact_price, share, tradable_share)
        if bid_unit.stock_id in position_dict.keys(): # update positions
            old_share = position_dict[bid_unit.stock_id].share
            old_cost_price = position_dict[bid_unit.stock_id].cost_price
            position.share += old_share
            # Calculate weighted average cost price
            position.cost_price = (bid_unit.transact_shares * bid_unit.transact_price + old_share * old_cost_price) / position.share
        position_dict[bid_unit.stock_id] = position
#        self.logger.info(f'buy stock -- stock_id: {bid_unit.stock_id}, share: {bid_unit.transact_shares}, cost_cash = {cost_cash}')
        self.trade_info.append([bid_unit.stock_id, bid_unit.transact_price, np.nan, bid_unit.transact_shares])
        trade_cost = bid_unit.transact_price * bid_unit.transact_shares * self.config.trade_fee
        self.account.available_cash -= (cost_cash + trade_cost)
        self.account.cash -= (cost_cash + trade_cost)
#        self.logger.info(f'available_cash = {self.account.available_cash}')
        return True


    def update_positions(self, bid_unit, bid_type):
        position_dict = {s.stock_id:s for s in self.account.positions}
        st = False
        if bid_type == 1:
            st = self.sell_positions(bid_unit, position_dict)
        elif bid_type == 0:
            st = self.buy_positions(bid_unit, position_dict)
        if st:
            self.account.positions = list(position_dict.values())
        return st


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
        logger = get_logger(f'./logs/fake_client.log')
        fake_client = FakeClient(**config, logger = logger)
        fake_client.print_account()
