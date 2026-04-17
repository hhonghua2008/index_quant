


import copy
import numpy as np
import cvxpy as cvx


class ConstantSpawn:
    def __init__(self, const):
        self.const = cvx.Parameter(nonneg = True)
        self.const.value = const

    def __call__(self, h):
        return self.const


class SpawnedBarraFormula:
    def __init__(self, barra_loading, output_array, hedge = None, dynamic_book = False):
        self.barra_loading = barra_loading
        self.output_array = output_array
        self.hedge = hedge
        self.dynamic_book = dynamic_book

    def __call__(self, h):
        if self.hedge is not None:
            if self.dynamic_book:
                h = h - self.hedge * cvx.sum(h)
            else:
                h = h - self.hedge
        risk = h.T @ self.barra_loading
        if self.output_array:
            return cvx.abs(risk)
        return cvx.sum_squares(risk)

















class SpawnedVolatilityFormula:
    def __init__(self, risk, hedge = None, dynamic_book = False):
        self.risk = risk
        self.hedge = hedge
        self.dynamic_book = dynamic_book

    def __call__(self, h):
        if h.ndim == 2:
            h = cvx.sum(h, axis = 1)
        if self.hedge is not None:
            if self.dynamic_book:
                h = h - self.hedge * cvx.sum(h)
            else:
                h = h - self.hedge
        if isinstance(self.risk, np.ndarray):
            risk = cvx.multiply(h, self.risk)
        else:
            risk = h * self.risk
        return cvx.sum_squares(risk)















class SpawnedSlippageFormula:
    def __init__(self, volume, last_hold, capital, power_volume, power_tvr, output_array, risk = None):
        self.volume = volume
        self.capital = capital
        self.power_volume = power_volume
        self.power_tvr = power_tvr
        self.risk = risk
        self.last_hold = last_hold
        self.output_array = output_array

    def __call__(self, h):
        tvr = cvx.abs(h - self.last_hold)
        if self.last_hold.ndim == 2:
            tvr = cvx.sum(tvr, axis = 1)
        if self.power_volume == 0:
            if self.power_tvr == 1:
                return cvx.sum(tvr)
            elif self.power_tvr == 2:
                return cvx.sum_squares(tvr)

        volume = self.volume / self.capital
        volume[volume < 1e-6] = 1e-6
        if self.power_volume != 1:
            volume = volume ** self.power_volume
        if self.power_tvr != 1:
            tvr = cvx.power(tvr, self.power_tvr)
        if self.power_volume == 0:
            slippage = tvr
        else:
            slippage = tvr / volume
        if self.risk is not None:
            if isinstance(self.risk, np.ndarray):
                slippage = cvx.multiply(slippage, self.risk)
            else:
                slippage = slippage * self.risk
        if not self.output_array:
            slippage = cvx.sum(slippage)
        return slippage


class SpawnedHoldRiskFormula:
    def __init__(self, valid = None):
        self.valid = valid


    def __call__(self, h):
        h = cvx.multiply(h, self.valid)
        risk = cvx.sum(cvx.power(h, 2.0))

        return risk



class SpawnedHoldCostFormula:
    def __init__(self, volume, last_hold, capital, power_volume, power_hold, output_array, bound = None, valid = None, count_book = True):
        self.volume = volume
        self.capital = capital
        self.power_volume = power_volume
        self.power_hold = power_hold
        self.output_array = output_array
        self.bound = bound
        self.valid = valid
        self.count_book = count_book

        if self.bound is None or self.power_volume == 0:
            return
        if last_hold.ndim == 2:
            if self.count_book:
                last_hold = abs(last_hold)
            last_hold = np.sum(last_hold, axis = 1)
        self.last_hold = abs(last_hold)

    def __call__(self, h):
        h = cvx.multiply(h, self.valid)
        if h.ndim == 2:
            if self.count_book:
                h = cvx.abs(h)
            h = cvx.sum(h, axis = 1)
        h = cvx.abs(h)
        if self.power_volume == 0:
            if self.power_hold != 1:
                h = cvx.power(h, self.power_hold)
            if not self.output_array:
                h = cvx.sum(h)
            return h

        volume = self.volume / self.capital

        if self.bound is not None:
            bar = self.last_hold / self.bound
            volume[volume < bar] = bar[volume < bar]
        volume[volume < 1e-6] = 1e-6

        if self.power_hold != 1.:
            h = cvx.power(h, self.power_hold)
        if self.power_volume != 1:
            volume = volume ** self.power_volume
        percentage = h / volume
        if not self.output_array:
            percentage = cvx.sum(percentage)
        return percentage


class SpawnedTotalHoldFormula:
    def __init__(self, need_abs):
        self.need_abs = need_abs
        
    def __call__(self, h):
        if self.need_abs:
            return cvx.sum(cvx.abs(h))
        else:
            return cvx.sum(h)



















































class SpawnedHoldRangeFormula:
    def __init__(self, valid):
        self.valid = valid

    def __call__(self, h):
        h = cvx.multiply(h, self.valid)
        return h
