


import logging
import os
import numpy as np
import pandas as pd
import torch

from sig2hold.utils.utils import *
from sig2hold.formula.constant import *
from sig2hold.formula.spawned_formula import *


class BaseFormula:


    
    _REQUIRED_PARAMS = [FormulaConst.NAME,
                        FormulaConst.UNIV,
                        FormulaConst.BACKDAYS]

    _OPTIONAL_PARAMS = [
        FormulaConst.PERIODIC_TIMEFLOW
    ]

    def __init__(self, **kwargs):
        set_params(self, kwargs, BaseFormula._REQUIRED_PARAMS, optional = False)
        set_params(self, kwargs, BaseFormula._OPTIONAL_PARAMS, optional = True)
        if isinstance(self.periodic_timeflow, int):
            self.periodic_timeflow = [self.periodic_timeflow]

    def setup(self, **kwargs):
        raise NotImplementedError

    def spawn(self, time_id, current_status):
        return self._spawn(time_id, current_status)

    def _spawn(self, time_id, last_hold):
        raise NotImplementedError

    def load_index_weight(self, index):




        index_weight = self.univ.get_index_weight(index)[self.backdays:] / 100.
        index_weight = fillna(index_weight, fill_value = 0.)
        assert np.isfinite(index_weight).all()
        return index_weight

    def load_volatility(self, risk_type, fill_value = None):




#        risk = self.univ.load(f"BARRA/{risk_type}.npy")[self.backdays:]
        risk = np.ones((self.univ.shape))[self.backdays:]
        risk = (risk ** 0.5) / 100.
        
        # delay = 1, use today's valid
        valid = self.univ.get_valid(delay = 1)[self.backdays:]
        valid = valid.reshape(valid.shape[0], -1, valid.shape[-1])
        valid = valid[:, 0, :]
        risk = apply_valid(risk, valid, fill_value = fill_value)
        assert np.isfinite(risk).all()
        return np.nanmean(risk, axis = -1)

    def load_ma_data(self, data_path, ma_len, fill_value = None):






        assert ma_len <= self.backdays, 'ma_len should be smaller than backdays'
        data = self.univ.load(data_path)
#        zdt = self.univ.get_zdt(delay = 1)
        zdt = self.univ.get_zdt(delay = 1) & self.univ.get_open_zdt(delay = 1)
        valid = self.univ.get_valid(delay = 1)
        data = rolling_pad(data, valid, zdt)
        data = rolling_mean(data, window = ma_len)
        data = data[self.backdays:]
        data = apply_valid(data, valid[self.backdays:], fill_value = fill_value)
        assert np.isfinite(data).all()
        return data

    def index_data(self, data, idx, idx_of_cs = -1):
        if self.periodic_timeflow is None:
            return data[idx]
        idx = np.unravel_index(idx, self.periodic_timeflow)
        idx = idx[:len(data.shape[:idx_of_cs])]
        return data[idx]

    def save_debug_info(self, data_name, data_content):
        if logging.DEBUG >= logging.root.level:
            os.makedirs("exceptions/", exist_ok = True)
            filename = f"{self.name}_{data_name}.npy"
            logging.debug(f"saving {filename} ...")
            np.save(f"exceptions/{filename}", data_content)

    def set_bound(self, bound):








        if isinstance(bound, list):
            assert len(bound) <= 2
        else:
            bound = [bound]
        self._bound = [self._set_bound(_bound) for _bound in bound]

    def _set_bound(self, bound):
        if isinstance(bound, dict):
            value = bound.get(*FormulaConst.BOUND)
            if isinstance(value, list):
                value = np.array(value)
            loose_factor = bound.get(*FormulaConst.LOOSE_FAC)
            max_loost_times = bound.get(*FormulaConst.MAX_LOOSE_TIMES)
        else:
            value = bound
            loose_factor = 1.
            max_loost_times = None
        return Namespace(value = value, loose_factor = loose_factor, max_loost_times = max_loost_times)

    def set_weight(self, weight):
        self.weight = weight

    def get_bound(self, time_id, current_status, loose_n = 0.):




        bound = []
        for _bound in self._bound:
            if _bound.value is None:
                bound.append(None)
            else:
                if _bound.max_loost_times is not None and loose_n >= _bound.max_loost_times:
                    bound.append(None)
                else:
                    if isinstance(_bound.value, str):
                        bound_value = eval(_bound.value)
                    else:
                        bound_value = _bound.value
                    if bound_value is None:
                        bound.append(None)
                    else:
                        bound.append(bound_value * (_bound.loose_factor ** loose_n))
        if len(bound) == 2 and bound[0] == bound[1]:
            return [bound[0]]
        return bound

    def get_weight(self, time_id):
        return self.weight


class BarraFormula(BaseFormula):
    



    _OPTIONAL_PARAMS = [
        BarraFormulaConst.OUTPUT_ARRAY,
        BarraFormulaConst.MA_LEN,
        BarraFormulaConst.HEDGE_TYPE,
        BarraFormulaConst.BARRA_FAC,
        BarraFormulaConst.INDUSTRY,
        BarraFormulaConst.IND_IDX,
        BarraFormulaConst.LOOSE_BOUND,
        BarraFormulaConst.DYNAMIC_BOOk,
    ]

    def __init__(self, **kwargs):
        super(BarraFormula, self).__init__(**kwargs)
        set_params(self, kwargs, BarraFormula._OPTIONAL_PARAMS, optional = True)
        self.barra_loading = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        assert self.ma_len <= self.backdays, 'ma_len should be smaller than backdays'
        barra_loading = self.univ.get_barra_loading(
            factors = self.barra_factors, industry = self.industry,
            normalize = False, set_inf = False
        )
        if 'IND' in self.barra_factors and self.ind_idx is not None:
            assert self.barra_factors.index('IND') == len(self.barra_factors) - 1
            ind_idx = [i + len(self.barra_factors) - 1 for i in self.ind_idx]
            reserved_idx = list(range(len(self.barra_factors) - 1)) + ind_idx
            barra_loading = barra_loading[..., reserved_idx]

        long_term_barra_loading = rolling_mean(barra_loading, window = self.ma_len, idx_of_cs = -2)[self.backdays:]
        barra_loading = barra_loading[self.backdays:]
        long_term_barra_loading = np.where(np.isfinite(barra_loading), long_term_barra_loading, 0.)
        self.barra_loading = fillna(long_term_barra_loading, fill_value = None, idx_of_cs = -2)
        assert np.isfinite(self.barra_loading).all()
        self.save_debug_info("barra_loading", self.barra_loading)

        if self.hedge is not None:
            self.hedge = self.load_index_weight(self.hedge)
            self.save_debug_info("hedge", self.hedge)

        if self.periodic_timeflow is not None:
            self.periodic_timeflow = [self.barra_loading.shape[0]] + self.periodic_timeflow
    
    def get_bound(self, time_id, current_status, loose_n = 0.):
        bound = super().get_bound(time_id, current_status, loose_n = loose_n)
        if not self.loose_bound:
            return bound


        lower_bound = current_status['lower_bound'] * current_status['valid'] + \
            current_status['last_hold'] * (1 - current_status['valid'])
        barra_loading = self.index_data(self.barra_loading, time_id, -2)
        if self.hedge is not None:
            hedge = self.index_data(self.hedge, time_id)
            lower_bound = lower_bound - hedge
        lower_bound = lower_bound.T @ barra_loading


        if lower_bound is None or bound[1] is None:
            self_upper_bound = bound[1]
        elif (bound[1] >= lower_bound + 1e-8).all():
            self_upper_bound = bound[1]
        else:
            self_upper_bound = np.ones_like(lower_bound) * bound[1]
            loosed_lower_bound = lower_bound + 1e-8
            chooser = bound[1] < loosed_lower_bound
            self_upper_bound[chooser] = loosed_lower_bound[chooser]
        return [bound[0], self_upper_bound]

    def _spawn(self, time_id, current_status):
        hedge = None if self.hedge is None else self.index_data(self.hedge, time_id)
        return SpawnedBarraFormula(self.index_data(self.barra_loading, time_id, -2), self.output_array, hedge, dynamic_book = self.dynamic_book)



























































































































































class VolatilityFormula(BaseFormula):




    _OPTIONAL_PARAMS = [
        VolatilityFormulaConst.HEDGE_TYPE,
        VolatilityFormulaConst.RISK_TYPE,
        VolatilityFormulaConst.DYNAMIC_BOOk,
    ]

    def __init__(self, **kwargs):
        super(VolatilityFormula, self).__init__(**kwargs)
        set_params(self, kwargs, VolatilityFormula._OPTIONAL_PARAMS, optional = True)
        self.risk = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        self.risk = self.load_volatility(self.risk_type, fill_value = None)
        self.save_debug_info("risk", self.risk)
        if self.hedge is not None:
            self.hedge = self.load_index_weight(self.hedge)
            self.save_debug_info("hedge", self.hedge)

        if self.periodic_timeflow is not None:
            self.periodic_timeflow = [self.risk.shape[0]] + self.periodic_timeflow


    def _spawn(self, time_id, current_status):



        hedge = None if self.hedge is None else self.index_data(self.hedge, time_id)
        return SpawnedVolatilityFormula(self.index_data(self.risk, time_id, len(self.risk)), hedge, dynamic_book = self.dynamic_book)


class SlippageFormula(BaseFormula):



    _REQUIRED_PARAMS = [SlippageFormulaConst.CAPITAL]

    _OPTIONAL_PARAMS = [
        SlippageFormulaConst.MA_LEN,
        SlippageFormulaConst.POW_TVR,
        SlippageFormulaConst.POW_VOLUME,
        SlippageFormulaConst.VOLUME_PATH,
        SlippageFormulaConst.OUTPUT_ARRAY,
        SlippageFormulaConst.RISK_TYPE,
        SlippageFormulaConst.CAPITAL_UNIT,
    ]

    def __init__(self, **kwargs):
        super(SlippageFormula, self).__init__(**kwargs)
        set_params(self, kwargs, SlippageFormulaConst._REQUIRED_PARAMS, optional = False)
        set_params(self, kwargs, SlippageFormulaConst._OPTIONAL_PARAMS, optional = True)
        self.volume = None
        self.risk = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        self.volume = self.load_ma_data(self.volume_path, self.ma_len, fill_value = None)
        self.save_debug_info("volume", self.volume)
        if self.risk_type is not None:
            self.risk = self.load_volatility(self.risk_type, fill_value = None)
            self.save_debug_info("risk", self.risk)

        if self.periodic_timeflow is not None:
            self.periodic_timeflow = [self.volume.shape[0]] + self.periodic_timeflow

    def _spawn(self, time_id, current_status):
        last_hold = current_status['last_hold']
        volume = self.index_data(self.volume, time_id)
        risk = None if self.risk is None else self.index_data(self.risk, time_id, len(self.risk))
        return SpawnedSlippageFormula(volume, last_hold, self.capital / self.capital_unit,
                                      self.power_volume, self.power_tvr, self.output_array, risk)


class HoldRiskFormula(BaseFormula):

    def __init__(self, **kwargs):
        super(HoldRiskFormula, self).__init__(**kwargs)


    def _spawn(self, time_id, current_status):
        valid = current_status['valid']
        return SpawnedHoldRiskFormula(valid = valid)


class HoldCostFormula(BaseFormula):




    _REQUIRED_PARAMS = [HoldCostFormulaConst.CAPITAL]

    _OPTIONAL_PARAMS = [
        HoldCostFormulaConst.MA_LEN,
        HoldCostFormulaConst.POW_HOLD,
        HoldCostFormulaConst.POW_VOLUME,
        HoldCostFormulaConst.OUTPUT_ARRAY,
        HoldCostFormulaConst.VOLUME_PATH,
        HoldCostFormulaConst.BOUND,
        HoldCostFormulaConst.CAPITAL_UNIT,
        HoldCostFormulaConst.COUNT_BOOK,
    ]

    def __init__(self, **kwargs):
        super(HoldCostFormula, self).__init__(**kwargs)
        set_params(self, kwargs, HoldCostFormula._REQUIRED_PARAMS, optional = False)
        set_params(self, kwargs, HoldCostFormula._OPTIONAL_PARAMS, optional = True)
        self.volume = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        if self.volume_path is not None:
            self.volume = self.load_ma_data(self.volume_path, self.ma_len, fill_value = None)
            self.save_debug_info("volume", self.volume)

            if self.periodic_timeflow is not None:
                self.periodic_timeflow = [self.volume.shape[0]] + self.periodic_timeflow
        else:
            assert self.power_volume == 0

    def _spawn(self, time_id, current_status):
        last_hold = current_status['last_hold']
        valid = current_status['valid']
        volume = self.index_data(self.volume, time_id) if self.volume is not None else None
        return SpawnedHoldConstFormula(volume, last_hold, self.capital / self.capital_unit,
                                       self.power_volume, self.power_hold, self.output_array,
                                       self.bound, valid = valid, count_book = self.count_book)

class TotalHoldFormula(BaseFormula):



    _OPTIONAL_PARAMS = [TotalHoldFormulaConst.ABS]
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        set_params(self, kwargs, TotalHoldFormula._OPTIONAL_PARAMS, optional = True)
        logging.info(f'abs = {self.abs}')

    def _spawn(self, time_id, current_status):
        return SpawnedTotalHoldFormula(need_abs = self.abs)
























class HoldRangeFormula(BaseFormula):



    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def get_bound(self, time_id, current_status, loose_n = 0.):
        bound = super().get_bound(time_id, current_status, loose_n = loose_n)
        lower_bound = current_status.get('lower_bound', None)
        upper_bound = current_status.get('upper_bound', None)


        if lower_bound is None or bound[1] is None:
            self_upper_bound = bound[1]
        elif (bound[1] >= lower_bound + 1e-8).all():
            self_upper_bound = bound[1]
        else:
            self_upper_bound = np.ones_like(lower_bound) * bound[1]
            loosed_lower_bound = lower_bound + 1e-8
            chooser = bound[1] < loosed_lower_bound
            self_upper_bound[chooser] = loosed_lower_bound[chooser]

        if upper_bound is None or bound[0] is None:
            self_lower_bound = bound[0]
        elif (bound[0] <= upper_bound + 1e-8).all():
            self_lower_bound = bound[0]
        else:
            self_lower_bound = np.ones_like(upper_bound) * bound[0]
            loosed_upper_bound = upper_bound + 1e-8
            chooser = bound[0] > loosed_upper_bound
            self_lower_bound[chooser] = loosed_upper_bound[chooser]

        return [self_lower_bound, self_upper_bound]

    def _spawn(self, time_id, current_status):
        valid = current_status['valid']
        return SpawnedHoldRangeFormula(valid = valid)

        
