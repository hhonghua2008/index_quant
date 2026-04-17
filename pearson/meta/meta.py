import os, sys
import re
import scipy as sp
from scipy import stats
import numpy as np
import pandas as pd
import torch
import copy
import types
from inspect import signature
from pearson.utils.UsimUniverse import UsimUniv
#from pearson.utils.readudata import Udata
from pearson import utils
from itertools import product

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
sys.path.insert(0, ".")

from config.log_utils import get_logger

class BasicUniv:
    _DEFAUL_FOLDER_PATHS = {
        'BaseData': 'BaseData',
        'industry': 'industry',
        'BARRA': 'BARRA',
        'BARRACOV': 'BARRACOV',
        'index': 'index',
        'suspend': 'suspend',
        'return': 'return',
        'twapreturn': 'return',
        'returnBP': 'returnBP',
        'next': 'next',
        'TWAP': 'TWAP'
    }

    def __init__(self,
            upath,
            uname = 'univequity',
            start_date = None,
            end_date = None,
            backdays = 0,
            folder_paths = None,
            short_list_path = None,
            tw_intraday_path = None,
            ):
        self.upath = upath
        self.uname = uname
        self.univ = UsimUniv(path = upath, name = uname).load()
        self.folder_paths = copy.deepcopy(BasicUniv._DEFAUL_FOLDER_PATHS)
        if folder_paths is not None:
            self.folder_paths.update(folder_paths)

        self.dates = self.univ.tradingdays.days
        self.tickers = self.univ.univinfo.inst_list
        
        if start_date:
            self.start_di = self.find_first_no_smaller_than(self.dates, start_date) - backdays
        else:
            self.start_di = 0
        if end_date:
            self.end_di = self.find_last_no_smaller_than(self.dates, end_date) + 1
        else:
            self.end_di = len(self.dates)
        self.dates = self.dates[self.start_di: self.end_di]
        self.n_days = self.end_di - self.start_di
        self.n_insts = len(self.tickers)
#        self.short_list = self.load_short_list(short_list_path)
        self.shape = (self.n_days, self.n_insts)
        self.total_timesteps = self.n_days
        self.tw_intraday_path = tw_intraday_path
#        self._cache = {}

    def find_first_no_smaller_than(self, arr, x):
        ans = np.where(arr >= x)[0]
        if len(ans) == 0:
            return arr.size - 1
        else:
            return ans[0]

    def find_last_no_smaller_than(self, arr, x):
        ans = np.where(arr <= x)[0]
        if len(ans) == 0:
            return 0
        else:
            return ans[-1]

    def load(self, path):
        # 跨平台路径拼接 (Linux/Windows)
        full_path = os.path.join(self.upath.rstrip('/\\'), *path.split('/'))
        data = np.load(full_path, allow_pickle = True)
        data = data[self.start_di:self.end_di,...]
        return data
    
    def get_suspend(self):
        return self.load(f'suspend/suspend.npy') != 0
    
    def get_cyb_kcb(self):
        def judge(ticker_id):
            if ticker_id.startswith('3'):
                return 1
            elif ticker_id.startswith('68'):
                return 1
            else:
                return 0
        return np.array([judge(ticker) for ticker in self.tickers])

    def get_industry(self, industry = 'xzindustry'):
        if industry == 'market':
            return np.zeros((self.n_days, self.n_insts))
        else:
            return self.load(f'{self.folder_paths["industry"]}/{industry}.npy')

#    def get_industryix(self, industry = 'zxindustry'):
#        ind = self.get_industry(industry)
#        indix = 

    def get_sse(self):
        out = np.full(self.shape, False, dtype = bool)
        out[:] = np.array([ticker.endswith('SSE') for ticker in self.tickers])
        return out

    def get_sze(self):
        out = np.full(self.shape, False, dtype = bool)
        out[:] = np.array([ticker.endswith('SZE') for ticker in self.tickers])
        return out
 
    def get_cyb(self):
        out = np.full(self.shape, False, dtype = bool)
        out[:] = np.array([ticker.startswith('30') for ticker in self.tickers])
        return out
    
    def get_kcb(self):
        out = np.full(self.shape, False, dtype = bool)
        out[:] = np.array([ticker.startswith('68') for ticker in self.tickers])
        return out
    
    def get_bj(self):
        out = np.full(self.shape, False, dtype = bool)
        out[:] = np.array([ticker.endswith('BJ') for ticker in self.tickers])
        return out
    
    def get_last_tradeday(self):
        pass

    def get_first_tradeday(self):
        pass
    
    def get_univ(self, univ = 'ALLEF'):
#        return self.load(f'{univ}/valid.npy')
        valid = self.load('ALLEF/valid.npy')
        if univ == 'KCB':
            kcb = self.get_kcb()
            valid = valid & kcb
        elif univ == 'CYB':
            cyb = self.get_cyb()
            valid = valid & cyb
        elif univ == 'BJ':
            bj = self.get_bj()
            valid = valid & bj
        else:
            risk =  self.get_risk()
            valid = valid & (~risk)
        return valid
    
    def get_st(self, univ = 'ALLEF'):
        st = self.load(f'{univ}/st.npy')
        return st
  

    def get_risk(self):
        kcb = self.get_kcb()
        cyb = self.get_cyb()
        bj = self.get_bj()
        risk = bj | kcb | cyb
        return risk


    # 默认valid是第二天的，如果要用当天的，delay = 1
    def get_valid(self, valid = 'ALLEF', delay = 0):
        valid = self.get_univ(valid)
        
        if delay > 0:
            valid[delay:, ...] = valid[:-delay, ...]
        
        st = self.get_st()
        valid = valid & (~st)
        return valid

    
    # delay = 0 时，表示第二天的valid, t + 1 / t 的涨跌停
    def get_mask(self, *args, **kwargs):
        valid = self.get_valid(*args, **kwargs)
#        open_zdt = self.get_open_zdt()
#        return valid & ~open_zdt
        return valid

    def apply_valid(self, data, *args, **kwargs):
        data = data.copy()
        valid = self.get_valid(*args, **kwargs)
        data[~valid] = np.nan
        return data
    
    def get_zt(self):
        raise NotImplementedError

    def get_dt(self):
        raise NotImplementedError

    # 涨跌停是第二天的，所以如果要当天的数据，delay = 1
    def get_zdt(self, delay = 0):
        zdt = self.get_zt() | self.get_dt()
        if delay > 0:
            zdt[delay:,...] = zdt[:-delay, ...]
        return zdt

    def get_open_zt(self):
        raise NotImplementedError

    def get_open_dt(self):
        raise NotImplementedError

    def get_open_zdt(self, delay = 0):
        open_zdt = self.get_open_zt() | self.get_open_dt()
        if delay > 0:
            open_zdt[delay:,...] = open_zdt[:-delay, ...]
        return open_zdt

    def filter_on_zdt(self, data):
        data = data.copy()
        zdt = self.get_zdt()
        data[zdt] = np.nan
        return data

    def filter_on_open_zdt(self, data):
        data = data.copy()
        zdt = self.get_open_zdt()
        data[zdt] = np.nan
        return data


    def no_trade_on_zdt(self, data):
        data = data.copy()
        zdt = self.get_zdt()
        data[zdt] = np.nan
        shape = data.shape
        data = data.reshape(-1, data.shape[-1])
        for di in range(1, data.shape[0]):
            data[di] = np.where(np.isfinite(data[di]), data[di], data[di - 1])
        return data.reshape(shape)

    def restrict_trade_on_zdt(self, data):
        data = data.copy()
        zt = self.get_zt()
        dt = self.get_dt()
        shape = data.shape
        data = data.reshape(-1, data.shape[-1])
        zt = zt.reshape(-1, data.shape[1])
        dt = dt.reshape(-1, data.shape[1])
        for di in range(1, data.shape[0]):
            data[di] = np.where(np.isfinite(data[di]), data[di], data[di - 1])
            data[di] = np.where(zt[di], np.minimum(data[di], data[di - 1]), data[di])
            data[di] = np.where(dt[di], np.maximum(data[di], data[di - 1]), data[di])
        return data.reshape(shape)

    def apply_neutral(self, data, *args, **kwargs):
        industry = self.get_industry(*args, **kwargs)
        data = data - utils.reduce_by_group(data, industry, func = 'mean', keepdims = True)
        return data

    def apply(self, data, univ = 'ALLEF', on_zdt = 'none', neutral = 'raw'):
        data = self.apply_valid(data, valid = univ)
        if on_zdt == 'none':
            pass
        elif on_zdt == 'filter':
#            data = self.filter_on_zdt(data)
            data = self.filter_on_open_zdt(data)
        elif on_zdt == 'no_trade':
            data = self.no_trade_on_zdt(data)
        elif on_zdt == 'restrict_trade':
            data = self.restrict_trade_on_zdt(data)
        else:
            raise TypeError('on_zdt')
        if neutral == 'none' or neutral == 'raw':
            pass
        else:
            data = self.apply_neutral(data, neutral)
        return data


    def get_index_weight(self, type):
        if type is None:
            return np.zeros([self.ret.shape[0], self.ret.shape[-1]])
        elif type == 'cap':
            cap = self.load('cap/floatcap.npy')
            index_weight = cap / np.nansum(cap, axis = -1, keepdims = True)
            return index_weight
        rescaled_prefix = 'rescaled_'
        equal_prefix = "equal_"
        if type.startswith(rescaled_prefix):
            type = type[len(rescaled_prefix):]
            index = self.load(f'{type}/weight.npy')
            rank = np.argsort(np.argsort(index))

            import re
            start, end = re.search("\d+", type).span()
            num_hedge = float(type[start:end])
            total_sum = num_hedge * (1 + (num_hedge / 100)) / 2
            first_term = 1 / total_sum
            step_size = ((num_hedge / 100) - 1) / (total_sum * (num_hedge - 1))

            rescaled_index = rank * step_size + first_term
            rescaled_index = np.where(np.isfinite(index), rescaled_index, index)
            rescaled_index = (rescaled_index / np.nansum(rescaled_index, axis = -1, keepdims = True)) * 100
            return rescaled_index

        if type.startswith(equal_prefix):
            type = type[len(equal_prefix):]
            index = self.load(f'{type}/valid.npy')
            index[np.isfinite(index)] = 1
            return (index / np.nansum(index, axis = -1, keepdims = True)) * 100
        else:
            return self.load(f'{type}/weight.npy')


    def derive_index_return(self, type, ret):
        wgt = self.get_index_weight(type)
        index_return = np.nansum(ret * wgt, axis = -1, keepdims = True) / np.nansum(wgt, axis = -1, keepdims = True)
        return index_return


    def get_barra_loading(self, factors = None, new_factors = None, industry = 'barra', normalize = True, set_inf = True, transpose = False):
        if factors is None:
            factors = ['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE', 'LIQUIDTY', 'SIZENL', 'IND']
        loading = []
        for f in factors:
            if f == 'IND':
                if industry != 'barra':
                    industry = self.get_industry(industry)
                    industry[industry < 0] = -1
                    industry += 1
                else:
                    industry = self.load_barra_once("IND")
                    industry[industry < 0] = 0
                num_industries = np.max(industry)
                one_hot_features = np.concatenate([np.zeros((1, num_industries)), np.eye(num_industries)], axis = 0)
                industry = one_hot_features[industry.flatten()].reshape(*industry.shape, num_industries)
                existing_industry = industry.reshape(-1, industry.shape[-1]).any(axis = 0)
                industry = industry[..., existing_industry]
                loading.append(industry)
            else:
                l = self.load_barra_once(f)[..., np.newaxis]
                if normalize:
                    loading.append(utils.cs_zscore(utils.clip_std(l)))
                else:
                    loading.append(l)
        loading = np.concatenate(loading, axis = -1)
        loading = utils.delay(loading)
        new_loading = []
        if new_factors is None:
            new_factors = []
        for f in new_factors:
            l = self.new_factor_loading(f)[..., np.newaxis]
            new_loading.append(l)
        loading = np.concatenate([loading] + new_loading, axis = -1)
        if transpose:
            loading = np.moveaxis(loading, -1, 0)
        if set_inf:
            loading[~np.isfinite(loading)] = 0.
        return loading

    def load_barra_once(self, f):
        return self.load(f'{self.folder_paths["BARRA"]}/{f}.npy')

    def get_barra_cov(self):
        barra_cov = self.load(f'{self.folder_paths["BARRACOV"]}/COV.npy', trim = False)
        return utils.delay(barra_cov)

    def get_barra_srisk(self):
        barra_risk = self.load(f'{self.folder_paths["BARRA"]}/SRISK.npy', trim = False)
        return utils.delay(barra_risk)

    def calc_barra_exposure(self, meta, barra_loading = None):
        if barra_loading is None:
            barra_loading = self.get_barra_loading()
        exposure = np.nansum(meta[..., np.newaxis] * barra_loading, axis = -2)
        return exposure

    def apply_barra_factor_decomposition(self, ret, barra_loading = None):
        if barra_loading is None:
            barra_loading = self.get_barra_loading()
        time_shape = ret.shape[:-1]

        factor_ret = np.full((*time_shape, barra_loading.shape[-1]), np.nan)
        spec_ret = np.full_like(ret, np.nan)
        for ti in range(1, np.prod(time_shape)):
            idx = np.unravel_index(ti, time_shape)
            msk = np.isfinite(ret[idx])
            if np.count_nonzero(msk) == 0:
                continue
            X = barra_loading[idx][msk]
            column_sum = np.sum(np.array(X), axis = 0)
            nonzero_idx = np.where(column_sum != 0)[0]
            X = X[:, nonzero_idx]

            R = ret[idx][msk]
            FMP = np.matmul(np.linalg.inv(np.matmul(X.T, X)), X.T)
            factor_ret[idx][nonzero_idx] = np.matmul(FMP, R)
            spec_ret[idx] = ret[idx] - np.matmul(barra_loading[idx][:, nonzero_idx], factor_ret[idx][nonzero_idx])
        return factor_ret, spec_ret

    def calc_barra_decomposed_return(self, meta, ret, barra_loading = None):
        if barra_loading is None:
            barra_loading = self.get_barra_loading()
        factor_ret, spec_ret = self.apply_barra_factor_decomposition(ret, barra_loading)
        exposure = self.calc_barra_exposure(meta, barra_loading)
        return exposure * factor_ret, np.nansum(meta * spec_ret, axis = -1)

    def apply_barra_factor_neutral(self, data, barra_loading = None):
        return self.apply_barra_factor_decomposition(data, barra_loading)[1]

    def get_barra_neutral_return(self, return_type, barra_loading = None):
        return self.apply_barra_factor_neutral(self.load(f'returnBP/{return_type}.npy'), barra_loading = barra_loading)

    def group_by_agg(self, meta = None, ret = None, gather = None, reduce = None, group = None, filters = None, scale = False, **kwargs):
        if filters is not None:
            locals = {
                    'm': meta,
                    'meta': meta,
                    'r': ret, 
                    'ret': ret}
            filter_groups = [eval(f, {'np':np}, locals) if isinstance(f, str) else f for f in filters]

        data = gather(meta, ret)
        results = [utils.reduce_by_group(data, np.zeros_like(data), func = reduce).rename(columns = {0.: 'all'})]
        if group is not None:
            if isinstance(group, str):
                group_name = group
                group = self.get_industry(group)
            else:
                group_name = 'group'
            result = utils.reduce_by_group(data, group, func = reduce)
            result.columns = [f'{group_name} = {i}' for i in result.columns]
            results.append(result)
        if filters is not None:
            for i, (g, f) in enumerate(zip(filter_groups, filters)):
                name = (f if isinstance(f, str) else f'filter_i')
                if scale:
                    num_of_valid = g.sum(axis = -1, keepdims = True)
                    total_valid = np.isfinite(data).sum(axis = -1, keepdims = True)
                    illegal_idx = num_of_valid > total_valid
                    num_of_valid[illegal_idx] = total_valid[illegal_idx]
                    percent = num_of_valid / (total_valid + 1e-6)
                    result = utils.reduce_by_group(data * percent, g, func = reduce).drop(columns = False).rename(columns = {True:name})
                else:
                    result = utils.reduce_by_group(data, g, func = reduce).drop(columns = False).rename(columns = {True: name})
                results.append(result)
        return pd.concat(results, axis = 1)

    def ic(self, meta, ret, scale = False, **kwargs):
        def gather(meta, ret):
            meta = meta.copy()
            ret = ret.copy()
            meta[~np.isfinite(ret)] = np.nan
            meta = utils.cs_zscore(meta)
            meta[~np.isfinite(meta) & np.isfinite(ret)] = 0.
            ret = utils.cs_zscore(ret)
            return meta * ret
        return self.group_by_agg(meta = meta, ret = ret, gather = gather, reduce = 'mean', scale = scale, **kwargs)

    def ic_magi(self, meta, ret, filters, weight = None, normalize = True, clip = None, **kwargs):
        locals = {
                'm': meta,
                'meta': meta,
                'r': ret,
                'ret': ret,
                'self': self}
        filter_groups = [eval(f, {'np': np}, locals) if isinstance(f, str) else f for f in filters]
        meta = meta.copy()
        ret = ret.copy()
        meta[~np.isfinite(ret)] = np.nan
        if normalize:
            meta = utils.cs_zscore(meta)
            meta = (meta - np.nanmean(meta, axis = -1, keepdims = True)) / np.nanstd(meta, axis = -1, keepdims = True, ddof = True)
            ret = (ret - np.nanmean(ret, axis = -1, keepdims = True)) / np.nanstd(ret, axis = -1, keepdims = True, ddof = True)
            ret = utils.cs_zscore(ret)
            if clip is not None:
                meta = np.clip(meta, -clip, clip)

        if weight is None:
            weight = np.isfinite(ret) * 1.0

        results = []
        for g, f in zip(filter_groups, filters):
            _weight = g * weight
            l2_meta = np.sqrt(np.nansum(meta * meta * _weight, axis = -1))
            l2_ret = np.sqrt(np.nansum(ret * ret * _weight, axis = -1))
            corr = np.nansum(meta * ret * _weight, axis = -1) / (l2_meta * l2_ret + 1e-8)
            results.append(corr.reshape(-1))
        results = pd.DataFrame(np.stack(results, axis = -1), columns = [f'filter_{i}' for i in range(len(filters))])
        return results

    def pnl(self, meta, ret, commission = 0, hedgetype = '', index = None, booksize = 1.0, **kwargs):
        if hedgetype == 'index':
            if isinstance(index, str):
                if index == 'cap':
                    cap = self.load('cap/floatcap.npy')
                    index = np.nansum(cap[:, np.newaxis, :] * self.ret, axis = -1) / np.nansum(cap, axis = -1)[:, np.newaxis]
                else:
                    index = self.derive_index_return(index, ret)
            elif isinstance(index, np.ndarray):
                pass
            else:
                raise ValueError('index must be str or ndarray when hedgetype = index')
            ret = ret - index
        class Gather():
            def __init__(self, commission = 0., booksize = 1., longonly = False):
                self.commission = commission
                self.booksize = booksize
                self.longonly = longonly

            def rebate(self, hold, commission, ti_per_day, rebate_ratio = 0.5):
                tvr = hold[1:] - hold[:-1]
                tvr = np.concatenate([np.zeros([1, hold.shape[-1]]), tvr], axis = 0)
                tvr = tvr.reshape([-1, ti_per_day, hold.shape[-1]])

                hold_df = pd.DataFrame(hold)
                tvr = np.where(hold_df >= 0, hold_df, 0) - np.where(hold_df.shift(1).fillna(0.) >= 0, hold_df.shift(1).fillna(0.), 0)
                tvr = tvr.reshape([-1, ti_per_day, hold.shape[-1]])

                daily_cum_buy = np.sum(np.sum(np.where(tvr > 0, tvr, 0.), axis = -1), axis = -1)
                daily_cum_sell = - np.sum(np.sum(np.where(tvr < 0, tvr, 0.), axis = -1), axis = -1)

                rebate_commission = np.minimum(daily_cum_buy, daily_cum_sell) * commission * rebate_ratio
                rebate_commission = np.repeat(rebate_commission[:, np.newaxis], ti_per_day, axis = 1) / ti_per_day
                rebate_commission = np.repeat(rebate_commission[..., np.newaxis], hold.shape[-1], axis = -1) / hold.shape[-1]
                return rebate_commission.reshape([-1, hold.shape[-1]])

            def __call__(self, meta, ret):
                shape = meta.shape
                meta = meta.copy().reshape(-1, shape[-1])
                ret = ret.copy().reshape(-1, shape[-1])
                meta[~np.isfinite(ret)] = np.nan
                if self.longonly:
                    meta[meta < 0] = np.nan
                if self.booksize is not None:
                    meta = utils.rescale(meta, axis = -1) * self.booksize
                meta[~np.isfinite(meta) & np.isfinite(ret)] = 0
                total_commission = np.zeros_like(ret)
                total_commission[1:] = self.commission * abs(np.nan_to_num(meta[1:] - meta[:-1]))
                if 'rebate_ratio' in kwargs:
                    rebate_commission = self.rebate(meta, kwargs['commission_to_rebate'], shape[1], kwargs['rebate_ratio'])
                else:
                    rebate_commission = 0
                res = meta * ret - total_commission + rebate_commission
                return res.reshape(shape)

        gather = Gather(commission = commission, booksize = booksize, longonly = (hedgetype == 'beta' or hedgetype == 'index'))
        pnl = self.group_by_agg(meta = meta, ret = ret, gather = gather, reduce = 'sum', **kwargs)
        return pnl

    def mean(self, meta, **kwargs):
        def gather(meta, ret):
            return meta
        return self.group_by_agg(meta = meta, gather = gather, reduce = 'mean', **kwargs)

    def std(self, meta, **kwargs):
        def gather(meta, ret):
            return meta
        return self.group_by_agg(meta = meta, gather = gather, reduce = 'std', **kwargs)
    
    def get_real_hold(self, holding, capital = 40, trade_bar = 0.05, tvr_value = 'BaseData/tvrvalue.npy', mode = 'stric'):
        cap = capital * 1e8
        sell_bar = - trade_bar
        buy_bar = trade_bar

        tvr_value = self.load(tvr_value)
        zdt = self.get_zdt()
        valid = self.get_valid()
        tvr_value = tvr_value.reshape((-1, tvr_value.shape[-1]))
        zdt = zdt.reshape((-1, zdt.shape[-1]))
        valid = valid.reshape((-1, valid.shape[-1]))

        new_holding = [holding[0].copy()]

        for di in range(1, len(holding)):
            if mode == 'strict':
                last_holding = new_holding[-1]
            else:
                last_holding = holding[di-1]
            tvr = holding[di] - last_holding
            tvr = tvr / (tvr_value[di] / cap)
            tvr[~np.isfinite(tvr)] = 0.
            tvr[tvr < sell_bar] = sell_bar
            tvr[tvr > buy_bar] = buy_bar
            tvr = tvr * (tvr_value[di] / cap)
            tvr[~np.isfinite(tvr)] = 0.
            temp_holding = tvr + last_holding
            temp_holding[zdt[di]] = last_holding[zdt[di]]
            temp_holding[~valid[di]] = holding[di][~valid[di]]
            new_holding.append(temp_holding.copy())
        new_holding = np.stack(new_holding, axis = 0)
        return new_holding



class DailyUniv(BasicUniv):
    def __init__(self,
            upath,
            uname = 'univequity',
            start_date = None,
            end_date = None,
            folder_paths = None,
            univ = 'ALLEF',
            *args, **kwargs):
        super().__init__(upath = upath,
                uname = uname,
                start_date = start_date,
                end_date = end_date,
                folder_paths = folder_paths,
                *args, **kwargs)
        self.univ_type = univ


    def get_zt(self, valid = None):
        valid = self.get_valid(valid = valid)
        nr = self.get_next_return('close_ret')
        cyb_kcb = self.get_cyb_kcb()
        zt = np.where(cyb_kcb, nr > 0.195, nr > 0.095)
        zt = zt & valid
        return zt

    def get_dt(self, valid = None):
        valid = self.get_valid(valid = valid)
        nr = self.get_next_return('close_ret')
        cyb_kcb = self.get_cyb_kcb()
        dt = np.where(cyb_kcb, nr < -0.195, nr < -0.095)
        dt = dt & valid
        return dt

    def get_open_zt(self):
        nr = self.get_next_return('close_open_ret')
        cyb_kcb = self.get_cyb_kcb()
        open_zt = np.where(cyb_kcb, nr > 0.195, nr > 0.095)
        return open_zt

    def get_open_dt(self):
        nr = self.get_next_return('close_open_ret')
        cyb_kcb = self.get_cyb_kcb()
        open_dt = np.where(cyb_kcb, nr < -0.195, nr < -0.095)
        return open_dt
    
    def get_next_return(self, type = 'vwap_ret'):
        return self.load(f'{self.folder_paths["next"]}/{type}.npy')


    def get_raw_return(self, type = 'return'):
        if type in ['open_ret', 'close_ret', 'vwap_ret']:
            return self.load(f'{self.folder_paths["return"]}/{type}.npy')
        else:
            raise ValueError(f'Unknown return type: {type}')

#    def get_return(self, type = '', *args, **kwargs):
#        if type in ['return', 'twapreturn']:
#            import logging
#            return self.apply(utils.delay(self.get_raw_return(type), -1), *args, *kwargs)
#        return self.get_nreturn(folder_path = type, *args, **kwargs)

    def get_nreturn(self, folder_path = '', type = 'open_ret', *args, **kwargs):
        data = self.load(f'{folder_path}/{type}.npy')
        data = self.apply(data, *args, **kwargs)
        return data

    def get_index_return(self, type):
        pass

    def get_di(self):
        return np.tile(np.arange(self.start_di, self.end_di)[:, np.newaxis], (1, self.shape[1]))



class SimpleDailyUniv(DailyUniv):
    def __init__(self,
            upath,
            uname = 'univequity',
            start_date = None,
            end_date = None,
            folder_paths = None,
            return_type = 'return',
            univ = 'ALLEF',
            index = 'ZZ500',
            commission = 5e-4,
            ret_type = 'vwap_ret',
            short_list_path = None):
        super().__init__(upath, uname, start_date, end_date, folder_paths, univ, short_list_path = short_list_path)
        
        self.index = index
        self.commission = commission
        self.ret = self.get_nreturn(folder_path = return_type, type = ret_type, univ = self.univ_type)
        self.index_ret = self.derive_index_return(self.index, self.ret)
        self.nozdtret = self.apply(self.ret, on_zdt = 'filter', neutral = 'none')

    def IC(self, meta, filters = None, **kwargs):
        if filters == None:
            filters = ['meta < 0', 'meta > 0']
        return self.ic(utils.cs_zscore(self.apply(meta, univ = self.univ_type, on_zdt = 'filter')), self.nozdtret, filters = filters, **kwargs)

    def PNL(self, meta, commission = 7e-4, on_zdt = 'restrict_trade', hedgetype = 'index', index = None, booksize = None, **kwargs):
        if index is None:
            index = self.index_ret
        return self.pnl(self.apply(meta, univ = self.univ_type, on_zdt = on_zdt), self.ret, commission = commission, hedgetype = hedgetype, index = index, booksize = booksize, **kwargs)

    def HoldPNL(self, meta, commission = 7e-4, hedgetype = 'index', index = None, capital = 40, trade_bar = 0.05, on_zdt = 'none'):
        if index == None:
            index = self.index_ret
        hold = self.get_real_hold(meta, capital = capital, trade_bar = trade_bar)
        return self.PNL(hold, on_zdt = on_zdt, commission = commission, booksize = None, hedgetype = hedgetype)

    def SignalPNL(self, meta, commission = 0., hedgetype = 'beta', index = None, booksize = 1.0, **kwargs):
        return self.pnl(self.apply(utils.cs_zscore(meta), univ = self.univ_type, on_zdt = 'restrict_trade'), self.ret, commission = commission, hedgetype = hedgetype, index = index, booksize = booksize, **kwargs)

    
    def PNL_NO_FEE(self, meta, **kwargs):
        assert meta.ndim == 2, "meta should be shaped as (n_days, n_tickers)"
        pnl = np.sum(np.nan_to_num(meta * self.ret), axis = 1)
#        pnl = np.sum(np.nan_to_num(meta * self.nozdtret), axis = 1)
#        pnl = np.nan_to_num(meta * self.ret)
        return pnl


    def FEE(self, meta, **kwargs):
        assert meta.ndim == 2, "meta should be shaped as (n_days, n_tickers)"
        
        roll_meta = np.roll(meta, 1, axis = 0)
        roll_meta[-1, :] = roll_meta[-2, :]
        hold_diff = np.nan_to_num(roll_meta - meta)
#        fee = np.sum(hold_diff[hold_diff > 0]) * self.buy_commission + np.sum(np.abs(hold_diff[hold_diff < 0])) * self.sell_commission
#        fee = np.sum(hold_diff[hold_diff > 0], axis = 1) * self.commission + np.sum(np.abs(hold_diff[hold_diff < 0]), axis = 1) * self.commission
        fee = np.sum(np.abs(hold_diff), axis = 1) * self.commission
        fee = np.nan_to_num(fee)
        return fee


    def PNL_WITH_FEE(self, meta, **kwargs):
        pnl_no_fee = self.PNL_NO_FEE(meta)
        fee = self.FEE(meta)
        return pnl_no_fee - fee

    
    def TVR(self, meta, **kwargs):
        assert meta.ndim == 2, "meta should be shaped as (n_days, n_tickers)"
        roll_meta = np.roll(meta, 1, axis = 0)
        roll_meta[-1, :] = roll_meta[-2, :]
        tvr = np.sum(np.abs(np.nan_to_num(roll_meta - meta))) / meta.shape[0]
        return tvr


    def maxdd(self, meta):
        pnl = self.PNL_WITH_FEE(meta)
        cum_returns = np.cumsum(pnl)
        min_value = 10000
        max_value = -10000
        max_difference = 0
        for res in cum_returns:
            if res > max_value:
                max_value = res
                min_value = 10000
            elif res < min_value and max_value != -10000:
                min_value = res
                difference = max_value - min_value
                if difference > max_difference:
                    max_difference = difference
        return max_difference


    

if __name__ == '__main__':
    upath = './stock_data/numpy_data_inc_v2'
    univ = BasicUniv(upath)
    
    print(univ.dates)
    print(univ.tickers)
    mask = univ.get_mask()

    open = univ.load('open.npy')
    close = univ.load('close.npy')


