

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
from sig2hold.dionysios.dionysios import DailyDionysios
from pearson.meta.meta import DailyUniv , SimpleDailyUniv
from pearson.utils.UsimUniverse import UsimUnivInfo, UsimTradingDays


class DailyRunner(RunnerBase):
    def __init__(self, config, dates = None):
        super(DailyRunner, self).__init__(config, dates)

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
        exposure_def = self.load_exposures()
        transaction_cost = float(self.config.get(*RunnerConst.TRANSACTION_COST))
        num_tries_to_solve = self.config.get(*RunnerConst.NUM_TRIES_TO_SOLVE)
        solver_config = self.config.get(*RunnerConst.SOLVER_CONFIG)
        solver_type = solver_config.get(*RunnerConst.DAILY_SOLVER_TYPE)
        solver_config = solver_config.get(*RunnerConst.SOLVER_PARAMS)
        logging.info("seting up env ...")
        env = get_subclass_by_name(EnvBase, solver_type)(
            num_stocks = len(self.tickers),
            transaction_cost = transaction_cost,
            dirty_period_id = [],
            n_tries = num_tries_to_solve,
            **solver_config,
            **exposure_def
        )
        self._register_risk(env)
        self._register_constraints(env)
        return env

    # 交易前只能拿到当天的valid, zdt信息, zdt表示前一天涨停的股票，第二天不买
    def could_trade_which(self):





        valid = self.univ.get_valid(delay = 1)
        valid = np.where(valid, 1., 0.)
        valid = valid[self.valid_backdays:]
 
#        zdt = self.univ.get_zdt(delay = 1)
#        zdt = ~zdt[self.valid_backdays:]
#        valid = valid * zdt
       
        could_trade = np.where(self.univ.get_zdt(delay = 1) | ~self.univ.get_valid(delay = 1), 0., 1.)
#        could_trade = np.where(~self.univ.get_valid(delay = 1), 0., 1.)
        has_could_trade = could_trade.cumsum(axis = 0)[self.valid_backdays:]
        has_could_trade = np.where(has_could_trade > 0., 1., 0.)


        return valid * has_could_trade


    def get_dionysios(self):
        pearson_config = self.config[RunnerConst.PEARSON.name]
        univ_type = pearson_config.get(*RunnerConst.PEARSON_UNIV_TYPE_DAILY)
        return_type = pearson_config.get(*RunnerConst.PEARSON_RETURN_TYPE_DAILY)
        dionysios_config = {
            "univ": "SimpleDailyUniv",
            "univ_config": {
                "upath": self.univ_path,
                "start_date": self.dates[0],
                "end_date": self.dates[-1],
                "return_type": return_type,
                "univ": univ_type,
                "index": self.config.get(*RunnerConst.HEDGE)
            },
            "book_info": {
                "book_size": float(self.config.get(*RunnerConst.CAPITAL))
            }
        }
        if RunnerConst.DIONYSIOS_CONFIG.name in self.config:
            dionysios_config.update(self.config[RunnerConst.DIONYSIOS_CONFIG.name])
        return DailyDionysios(**dionysios_config)

    def regist_last_holding(self, last_holding = None):
        start_date_di = self.dionysios._date_to_di(self.dates[0])
        last_date = self.dionysios._di_to_date(start_date_di - 1)
        if last_holding is None:
#            last_holding = self.dionysios.udata.index_weight[start_date_di - 1] / 100
            last_holding = self.dionysios.udata.index_weight[start_date_di] / 100
#            last_holding = last_holding / np.sum(last_holding, axis = 0)
            last_holding = last_holding * np.zeros(last_holding.shape)
            last_holding[~np.isfinite(last_holding)] = 0.
        self.init_holding = last_holding
        self.dionysios.log_diony_hold(last_date, -1, last_holding)
    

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


    def run(self, experiment_id = None, signals = None, **redundant):
        logging.info("start optimizing ...")

        
        if signals is None:
            signals = self.signals
        assert signals.shape[0] == len(self.dates)
        assert signals.shape[-1] == len(self.tickers)
        signals = self.reweight_signals(signals)
        signals = self.get_predict_score(signals, self.volatility)

        # 限制持仓股票数量：只保留每天信号值最大的前N只股票
        max_stocks = self.config.get(*RunnerConst.MAX_STOCKS)
        if max_stocks is not None:
            logging.info(f"Limiting to top {max_stocks} stocks per day")
            # signals shape: (n_dates, n_stocks) 或 (n_dates, 1, n_stocks)
            if signals.ndim == 3:
                signals_2d = signals[:, 0, :]  # (n_dates, n_stocks)
            else:
                signals_2d = signals  # (n_dates, n_stocks)
            
            # 对每天的信号进行处理
            for i in range(signals_2d.shape[0]):
                daily_signal = signals_2d[i].copy()
                # 只考虑有效（非NaN、非无穷）的信号
                valid_mask = np.isfinite(daily_signal)
                if valid_mask.sum() == 0:
                    continue  # 如果当天没有有效信号，跳过
                
                # 只从有效信号中选择前max_stocks只
                valid_indices = np.where(valid_mask)[0]
                valid_signals = daily_signal[valid_indices]
                n_select = min(max_stocks, len(valid_indices))
                
                # 获取前n_select只股票的索引（按信号值降序）
                top_valid_idx = np.argsort(valid_signals)[-n_select:]
                top_indices = valid_indices[top_valid_idx]
                
                # 创建一个mask，只有前N只股票的信号保留，其他设为很小的值
                mask = np.zeros_like(daily_signal, dtype=bool)
                mask[top_indices] = True
                # 将不在前N只的股票信号设为很小的值，这样优化器不会选择它们
                signals_2d[i][~mask] = -1e6
            
            if signals.ndim == 3:
                signals = signals_2d[:, np.newaxis, :]  # 恢复3维形状
            else:
                signals = signals_2d

        holdings = self.env.solve_all(
            Namespace(signals = signals, dates = [[date, 0] for date in self.dates], tickers = self.tickers),
            self.dionysios,
            self.could_trade
        )
        
        metrics = self.config.get(*RunnerConst.METRIC)
        if metrics is not None:
            if self.dionysios.get_weight_ret_shares:
                logging.warning("when get_weight_ret_shares is True, metrics will no more effective")
                metrics = None
            else:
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

