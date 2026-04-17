

import os, sys
import numpy as np
import pandas as pd
import logging
import copy

from sig2hold.utils.utils import Namespace
from sig2hold.utils.utils import get_offset_tradingdate, get_subclass_by_name
from sig2hold.utils.utils import hold_to_real
from sig2hold.runner.base import RunnerBase
from sig2hold.runner.constant import RunnerConst
from sig2hold.solver.base import EnvBase
from sig2hold.metric.compute import compute
from pearson.meta.meta import DailyUniv , SimpleDailyUniv
from pearson.utils.UsimUniverse import UsimUnivInfo, UsimTradingDays


class SimpleRunner(RunnerBase):
    def __init__(self, config, dates = None):
        super(SimpleRunner, self).__init__(config, dates)

    def load_signals(self):
        signals = self.config.get(*RunnerConst.SIGNAL)
        if signals is None:
            return None
        logging.info("loading signals...")
        if not isinstance(signals, list):
            signals = [signals]
        
       
        all_signals = []
        for signal in signals:
            if isinstance(signal, str):
                signal = pd.read_csv(signal, index_col = 0)
            else:
                assert isinstance(signal, pd.DataFrame)
            if self.dates is None:
                self.dates = signal.index
            signal = signal.reindex(self.dates, columns = self.tickers, fill_value = np.nan)

            if self.start_date is not None:
                signal = signal[signal.index.get_level_values(0) >= self.start_date]
            if self.end_date is not None:
                signal = signal[signal.index.get_level_values(0) <= self.end_date]

            all_signals.append(signal.values)
        
        start_idx, end_idx = 0, len(self.dates)
        if self.start_date is not None:
            start_idx = self.dates.searchsorted(self.start_date, side='left')
        if self.end_date is not None:
            end_idx = self.dates.searchsorted(self.end_date, side='right')
        self.dates = self.dates[start_idx:end_idx]
        logging.info(f'process dates: {self.dates}')
        return np.stack(all_signals, axis = 1)

    def get_univ(self, univ_path, max_backdays = None):
        start_date = self.dates[0]
        end_date = self.dates[-1]
        univ_info = UsimUnivInfo(univ_path, name = 'univequity').load()
        univ_start_date = univ_info.start_date
        univ_dates = UsimTradingDays(univ_path, name = 'univequity').load().days
        valid_backdays = len(univ_dates[(univ_dates >= univ_start_date) & (univ_dates < start_date)])
        if max_backdays is not None:
            valid_backdays = min(valid_backdays, max_backdays)
        back_start_date = get_offset_tradingdate(start_date, univ_path, -valid_backdays)
        univ = DailyUniv(univ_path, start_date = back_start_date, end_date = end_date)
        return univ, valid_backdays

    def get_volatility(self, volatility_type):
        volatility = self._read_volatility(volatility_type)
        volatility = np.nanmean(volatility, axis = -1, keepdims = True)
        volatility = np.expand_dims(volatility, axis = 1)
        return volatility

    def load_env(self):
        return None

    # 交易前只能拿到当天的valid, zdt信息, zdt表示前一天涨停的股票，第二天不买
    def could_trade_which(self):





        valid = self.univ.get_valid(delay = 1)
        valid = np.where(valid, 1., 0.)
        valid = valid[self.valid_backdays:]
 
        zdt = self.univ.get_zdt(delay = 1)
        zdt = ~zdt[self.valid_backdays:]
       
        could_trade = np.where(self.univ.get_zdt(delay = 1) | ~self.univ.get_valid(delay = 1), 0., 1.)
#        could_trade = np.where(~self.univ.get_valid(delay = 1), 0., 1.)
        has_could_trade = could_trade.cumsum(axis = 0)[self.valid_backdays:]
        has_could_trade = np.where(has_could_trade > 0., 1., 0.)

        valid = valid * zdt

        return valid * has_could_trade


    def get_dionysios(self):
        return None

    def regist_last_holding(self, last_holding = None):
        if last_holding is None:
            valid = self.univ.get_valid()
            last_holding = np.zeros(valid[0].shape)
        self.init_holding = last_holding
        pass   

    def hold_to_share(self, hold):
        book_size = float(self.config.get(*RunnerConst.CAPITAL))
        close_price_path = self.config.get(*RunnerConst.CLOSE_PRICE_PATH)
        share_round_unit = self.config.get(*RunnerConst.SHARE_ROUND_UNIT)
        price = self.univ.load(close_price_path)[self.valid_backdays:]
        shares = book_size * hold / price 
        shares = (np.round(abs(shares) / share_round_unit) * share_round_unit).astype(int)
        df = pd.DataFrame(shares, index = self.dates, columns = self.tickers)
        melted_df = df.reset_index().melt(id_vars='index', var_name='ticker', value_name='shares')
        filtered_df = melted_df[melted_df['shares'] > 0]
        filtered_df = filtered_df.set_index('index')
        filtered_df = filtered_df[['ticker', 'shares']]
        filtered_df = filtered_df.sort_index()

        return filtered_df


    def calc_holdings(self, signals):
        # 将 signals 转换为二维数组，去掉多余的维度
        signals_reshaped = signals.reshape(signals.shape[0], signals.shape[2])  # (242, 5609)

        # 初始化 holdings 数组
        holdings = np.zeros_like(signals_reshaped)  # 创建与 signals_reshaped 相同形状的零数组

        # 选取每天的前10只股票并归一化
        for i, date in enumerate(self.dates):
            top_stocks_indices = np.argsort(signals_reshaped[i])[-10:]  # 获取前10只股票的索引
            top_stocks_weights = signals_reshaped[i, top_stocks_indices]
            total_weight = top_stocks_weights.sum()

            if total_weight > 0:  # 避免除以零
                normalized_weights = top_stocks_weights / total_weight
            else:
                normalized_weights = top_stocks_weights  # 如果总权重为0，保持原值

            holdings[i, top_stocks_indices] = normalized_weights  # 更新 holdings 数组

        return holdings


    def run(self, experiment_id = None, signals = None, **redundant):
        logging.info("start optimizing ...")

        if signals is None:
            signals = self.signals
        assert signals.shape[0] == len(self.dates)
        assert signals.shape[-1] == len(self.tickers)
        signals = self.reweight_signals(signals)
        signals = self.get_predict_score(signals, self.volatility)

        # todo: use top10 weights
        holdings = self.calc_holdings(signals)

        metrics = self.config.get(*RunnerConst.METRIC)
        if metrics is not None:
            hedge = self.config.get(*RunnerConst.HEDGE)
            capital = float(self.config.get(*RunnerConst.CAPITAL))
            pearson_config = self.config.get(*RunnerConst.PEARSON)
            return_type = pearson_config.get(*RunnerConst.PEARSON_RETURN_TYPE_DAILY)
            univ_type = pearson_config.get(*RunnerConst.PEARSON_UNIV_TYPE_DAILY)

            logging.info("start evaluating...")
            univ = SimpleDailyUniv(
                self.univ_path, start_date = self.dates[0], end_date = self.dates[-1], index = hedge,
                return_type = return_type, univ = univ_type)
            # TVR path and unit multiplier are configurable
            tvr_path = self.config.get(*RunnerConst.TVR_PATH)
            tvr_multiplier = self.config.get(*RunnerConst.TVR_UNIT_MULTIPLIER)
            tvr = univ.load(tvr_path) * tvr_multiplier
            # 明天bid, 所以要用明天的tvr
            tvr[:-1,...] = tvr[1:,...]
            # zdt已经是明天的zdt, 不用shift
            # zdt = univ.get_zdt()
            zdt = univ.get_zdt() & univ.get_open_zdt()

            # valid已经是明天的valid, 不用shift
            valid = univ.get_valid()
            tvr_limit = self.config.get(*RunnerConst.TVR_LIMIT)
            real_holding = hold_to_real(self.init_holding, holdings, tvr, capital, zdt, valid, tvr_limit=tvr_limit)

            shares = self.hold_to_share(real_holding)

            filedir = self.config.get('result_to')
            if not os.path.exists(filedir):
                os.makedirs(filedir)
            shares.to_csv(os.path.join(filedir, 'shares.csv'))
            
            metrics = compute(
                metrics, hold = real_holding, capital = capital, univ = univ,
                commission_fee = self.commission_fee, valid = self.could_trade, hedge = hedge
            )
            logging.info("metric is %s" % metrics)

        self.save_hold(holdings, experiment_id)
        return holdings, metrics

