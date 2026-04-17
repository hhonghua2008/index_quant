


import logging
import numpy as np

from sig2hold.utils.utils import ConstTuple, ConstValue
from pearson.meta.meta import DailyUniv


_METRIC_BOOK = {}


class MetricConst:
    HOLD = ConstTuple("hold", None)
    UNIV = ConstTuple("univ", None)
    CAPITAL = ConstTuple("capital", None)
    COMMISSION_FEE = ConstTuple("commission_fee", None)
    HEDGE = ConstTuple("hedge", "ZZ500")

    TVR_PATH = ConstTuple("tvr_path", "BaseData/tvrvalue.bin")


class BaseMetric:



    def __init__(self, *param, **kwargs):
        self.hold = kwargs[MetricConst.HOLD.name]
        self.univ = kwargs[MetricConst.UNIV.name]
        self.commission_fee = kwargs[MetricConst.COMMISSION_FEE.name]
        self.hedge = kwargs.get(*MetricConst.HEDGE)
        self.value = None
        self.name = type(self).__name__
        if len(param) != 0:
            self.name += '[' + ' '.join(param) + ']'

    def _pnl(self):
        hold = self._reshape_data(self.hold)
#        pnl = self.univ.PNL(hold, on_zdt = 'none', commission = self.commission_fee, booksize = None, hedgetype = 'index').values
        pnl = self.univ.PNL_WITH_FEE(hold)
        if isinstance(self.univ, DailyUniv):
            pnl = pnl.reshape(-1)
        else:
            pnl = pnl.reshape(len(self.univ.dates), -1).sum(axis = -1)
        return pnl

    def __call__(self):
        pass


    def _reshape_data(self, data):
        if not isinstance(self.univ, DailyUniv):
            data = data.reshape(len(self.univ.dates), -1, *data.shape[1:])
        return data

    def log_res(self, res):
        if self.name in _METRIC_BOOK:
            logging.info(f'{self.name} with value {_METRIC_BOOK[self.name]} has existed in history, overwrite')
        _METRIC_BOOK[self.name] = res
        logging.info(f'{self.name} is {res}')


class RET(BaseMetric):
    def __init__(self, *param, **kwargs):
        super(RET, self).__init__(*param, **kwargs)

    def __call__(self):
        if self.name in _METRIC_BOOK:
            return _METRIC_BOOK[self.name]
        pnl = self._pnl()
        prod_pnl = (pnl + 1).cumprod(axis = -1)
        logging.info(f'pnl = {prod_pnl}')
        res = float(pnl.sum())
        self.log_res(res)
        return res


class ANNRET(BaseMetric):
    def __init__(self, *param, **kwargs):
        super(ANNRET, self).__init__(*param, **kwargs)

    def __call__(self):
        if self.name in _METRIC_BOOK:
            return _METRIC_BOOK[self.name]
        pnl = self._pnl()
        tick_in_a_year = 250
        res = float(pnl.mean() * tick_in_a_year)
        self.log_res(res)
        return res


class IR(BaseMetric):
    def __init__(self, *param, **kwargs):
        super(IR, self).__init__(*param, **kwargs)

    def __call__(self):
        if self.name in _METRIC_BOOK:
            return _METRIC_BOOK[self.name]
        pnl = self._pnl()
        res = float(pnl.mean() * pnl.std())
        self.log_res(res)
        return res


class SHARPE(BaseMetric):
    def __init__(self, *param, **kwargs):
        super(SHARPE, self).__init__(*param, **kwargs)

    def __call__(self):
        if self.name in _METRIC_BOOK:
            return _METRIC_BOOK[self.name]
        pnl = self._pnl()
        tick_in_a_year = 250
        pnl_mean = pnl.mean() * 250
        pnl_std = pnl.std() * (tick_in_a_year ** 0.5)
        res = float(pnl_mean / pnl_std)
        self.log_res(res)
        return res


class VOL(BaseMetric):
    def __init__(self, *param, **kwargs):
        super(VOL, self).__init__(*param, **kwargs)

    def __call__(self):
        if self.name in _METRIC_BOOK:
            return _METRIC_BOOK[self.name]
        pnl = self._pnl()
        tick_in_a_year = 250
        res = float(pnl.std() * (tick_in_a_year **0.5))
        self.log_res(res)
        return res


class TVR(BaseMetric):
    def __init__(self, *param, **kwargs):
        super(TVR, self).__init__(*param, **kwargs)

    def __call__(self):
        if self.name in _METRIC_BOOK:
            return _METRIC_BOOK[self.name]
        if hasattr(self.univ, "TVR"):
            hold = self._reshape_data(self.hold)
            res = float(self.univ.TVR(hold).sum(axis = -1).mean())
        else:
            res = float(abs(self.hold[1:] - self.hold[:-1]).sum(axis = -1).mean())
        if not isinstance(self.univ, DailyUniv):
            res = res * int(self.univ.univ.univinfo.total_time_slots)
        self.log_res(res)
        return res






