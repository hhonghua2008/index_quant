


import numpy as np
import logging
import copy


from sig2hold.utils.utils import ConstTuple, ConstValue
from sig2hold.utils.utils import set_params


INF_SHARES = 1e15


class TRADE_CONSTRAINT_CONST:
    NAME = ConstTuple("name", None)


    LONG_SHORT_MODE = ConstTuple("mode", None)
    LONG_ONLY = ConstValue("long_only")
    SHARE = ConstTuple("share", 100)
    FUTURE_LONG_SHORT = ConstValue("future_long_short")


    UNIV = ConstTuple("univ", None)
    INVALID_KEEP_POS = ConstTuple("invalid_keep_pos", True)


class ConstraintBase:
    def _merge_bound(self, existed_bound, self_bound, lower = True):
        if existed_bound is None:
            return self_bound
        if self_bound is None:
            return existed_bound
        diff = existed_bound - self_bound
        if isinstance(diff, np.ndarray):
            diff[diff > 0] = 0
        else:
            diff = min(diff, 0)
        if lower:
            return self_bound + diff
        else:
            return existed_bound - diff

    def get_range(self, di, ti, current_book, existed_bound):
        raise NotImplementedError

    def correct_shares(self, di, ti, current_book, hold):
        raise NotImplementedError


class UnivValidOnly(ConstraintBase):



    def __init__(self, **kwargs):
        univ = kwargs.get(*TRADE_CONSTRAINT_CONST.UNIV)
        # valid用来修正昨天的shares, 可以用未来数据
        self.valid = univ.get_valid(valid = univ.univ_type)
        self.dates = copy.deepcopy(univ.dates)
        self.name = kwargs[TRADE_CONSTRAINT_CONST.NAME.name]
        self.invalid_keep_pos = kwargs.get(*TRADE_CONSTRAINT_CONST.INVALID_KEEP_POS)

    def _date_to_di(self, date):
        ans = np.where(self.dates >= date)[0]
        if len(ans) == 0:
            return len(self.dates) - 1
        else:
            return ans[0]

    def get_range(self, di, ti, current_book, existed_bound):
        date_di = self._date_to_di(di)
        valid = self.valid[date_di]
        if valid.ndim == 2:
            valid = valid[ti]

        current_book.weight.trade_which[~valid] = 0.
        current_book.weight.last_shares[~valid] = 0
        return existed_bound[0], existed_bound[1]

    def correct_shares(self, di, ti, current_book, expected_shares):
        if current_book.shares is None:
            return expected_shares
        date_di = self._date_to_di(di)
        valid = self.valid[date_di]
        if valid.ndim == 2:
            valid = valid[ti]
        if self.invalid_keep_pos:
            expected_shares[~valid] = current_book.shares[~valid]
        else:
            expected_shares[~valid] = 0
        return expected_shares












































class LongShort(ConstraintBase):
    def __init__(self, **kwargs):
        self.mode = kwargs[TRADE_CONSTRAINT_CONST.LONG_SHORT_MODE.name]
        self.name = kwargs[TRADE_CONSTRAINT_CONST.NAME.name]

    def get_range(self, di, ti, current_book, existed_bound):
        if self.mode == TRADE_CONSTRAINT_CONST.LONG_ONLY.value:
            lower_bound = self._merge_bound(
                existed_bound[0],
                np.zeros_like(current_book.weight.last_shares, dtype = int),
                lower = False
            )
            upper_bound = existed_bound[1]
        elif self.mode == TRADE_CONSTRAINT_CONST.FUTURE_LONG_SHORT.value:
            lower_bound = self._merge_bound(
                existed_bound[0],
                np.ones_like(current_book.weight.last_shares, dtype = int) * np.array([[0, -INF_SHARES]]),
                lower = False
            )
            upper_bound = self._merge_bound(
                existed_bound[1],
                np.ones_like(current_book.weight.last_shares, dtype = int) * np.array([[INF_SHARES, 0]]),
                lower = True
            )
        else:
            raise NotImplementedError
        return lower_bound, upper_bound

    def correct_shares(self, di, ti, current_book, expected_shares):
        if self.mode == TRADE_CONSTRAINT_CONST.LONG_ONLY.value:
            expected_shares[expected_shares < 0] = 0
        elif self.mode == TRADE_CONSTRAINT_CONST.FUTURE_LONG_SHORT.value:
            expected_shares[expected_shares[:,0] < 0, 0] = 0
            expected_shares[expected_shares[:,1] > 0, 1] = 0
        else:
            raise NotImplementedError
        return expected_shares



























































class CentupleShares(ConstraintBase):
    def __init__(self, **kwargs):
        self.name = kwargs[TRADE_CONSTRAINT_CONST.NAME.name]
        self.share = int(kwargs.get(*TRADE_CONSTRAINT_CONST.SHARE))
        univ = kwargs.get(*TRADE_CONSTRAINT_CONST.UNIV)
        self.is_kcb = np.array([True if _.startswith("688") else False for _ in univ.tickers])

    def get_range(self, di, ti, current_book, existed_bound):
        return existed_bound[0], existed_bound[1]

    def correct_shares(self, di, ti, current_book, expected_shares):
        if current_book.shares is None:
            expected_trade_shares = expected_shares
        else:
            expected_trade_shares = expected_shares - current_book.shares
        direction = np.where(expected_trade_shares < 0, -1, 1).astype(int)

        expected_trade_shares = (np.round(abs(expected_trade_shares) / self.share) * self.share).astype(int) * direction
        while self.is_kcb.ndim < expected_trade_shares.ndim:
            self.is_kcb = self.is_kcb[..., np.newaxis]
        expected_trade_shares[(abs(expected_trade_shares) < 200) & self.is_kcb] = 0
        if current_book.shares is None:
            shares = expected_trade_shares
        else:
            shares = current_book.shares + expected_trade_shares

        shares[expected_shares == 0] = 0
        shares[(shares * expected_shares) < 0] = 0
        return shares


