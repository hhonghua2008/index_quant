


import numpy as np
import logging
import copy


from sig2hold.utils.utils import ConstTuple
from sig2hold.utils.utils import set_params
from sig2hold.utils.utils import get_subclass_by_name
from sig2hold.utils.utils import Namespace
from sig2hold.utils.utils import get_offset_tradingdate
from sig2hold.dionysios.trading_constraint import ConstraintBase
from sig2hold.dionysios.trading_constraint import INF_SHARES

from pearson.meta.meta import BasicUniv, SimpleDailyUniv
#from pearson.meta.meta import DailyUniv


class DionysiosConst:
    UNIV_TYPE = ConstTuple("univ", None)
    UNIV_CONFIG = ConstTuple("univ_config", None)
    BOOK_INFO = ConstTuple("book_info", None)
    GETWEIGHT_RET_SHARES = ConstTuple("get_weight_ret_shares", False)



    STATIC_BOOK = ConstTuple("static_book", False)


    UNIV_PATH = ConstTuple("upath", None)
    START_DATE = ConstTuple("start_date", None)


    TRADE_CONSTRAINT = ConstTuple("trading_constraints", [])
    DEFAULT_DAILY_TRADE_CONSTRAINT = ConstTuple("trading_constraints", [
        {
            "name": "invalid_keep_pos",
            "type": "UnivValidOnly",
        },
        {
            "name": "long_only",
            "type": "LongShort",
            "mode": "long_only"
        },
        {
            "name": "centuple_trade_shares",
            "type": "CentupleShares",
        }
    ])
   























    BOOK_SIZE = ConstTuple("book_size", 10000000)


    DIO_POST_CLIP = ConstTuple("dio_post_clip", False)


class DionysiosInterface:
    def log_diony_hold(self, di, ti, hold):
        raise NotImplementedError


    def get_diony_status(self, di, ti):
        raise NotImplementedError

    
    def get_pos(self, di, ti):
        raise NotImplementedError


    def log_status(self, di, ti, book_status):
        raise NotImplementedError








class DionysiosBase(DionysiosInterface):
    _REQURIED_PARAMS = [
        DionysiosConst.UNIV_TYPE, DionysiosConst.UNIV_CONFIG,
    ]
    _OPTIONAL_PARAMS = [
        DionysiosConst.BOOK_INFO, DionysiosConst.TRADE_CONSTRAINT,
        DionysiosConst.GETWEIGHT_RET_SHARES,
    ]

    def __init__(self, **kwargs):
        set_params(self, kwargs, self._REQURIED_PARAMS, optional = False)
        set_params(self, kwargs, self._OPTIONAL_PARAMS, optional = True)

        self.start_date = self.univ_config[DionysiosConst.START_DATE.name]
        univ_path = self.univ_config[DionysiosConst.UNIV_PATH.name]

        try:
            uname = self.univ_config['uname']
        except:
            uname = "univequity"

        last_date = get_offset_tradingdate(self.start_date, univ_path, 2, uname = uname)
#        last_date = get_offset_tradingdate(self.start_date, univ_path, 1, uname = uname)

        univ_config = copy.deepcopy(self.univ_config)
        univ_config[DionysiosConst.START_DATE.name] = last_date

        self.univ = get_subclass_by_name(BasicUniv, self.univ)(**univ_config)
        self.dates = copy.deepcopy(self.univ.dates)

        self.expected_shares = None
        self.current_time = None

        self._init_trading_constraints()
        self.udata = self._load_udata()
        self.current_book = self._load_book(self.book_info)

    def _init_trading_constraints(self):
        trading_constraints = []
        for trading_constraint_config in self.trading_constraints:
            type = trading_constraint_config['type']
            trading_constraints.append(get_subclass_by_name(ConstraintBase, type)(
                **trading_constraint_config,
                univ = self.univ
            ))
        self.trading_constraints = trading_constraints

    def _init_book(self, init_book_info = None):
        raise NotImplementedError




    def _load_udata(self):
        raise NotImplementedError
    



    def _set_current_book(self, di, ti):
        raise NotImplementedError





    def _get_current_price(self, di, ti):
        raise NotImplementedError




    def _date_to_di(self, date):
        ans = np.where(self.dates >= date)[0]
        if len(ans) == 0:
            return len(self.dates) - 1
        else:
            return ans[0]

    def _di_to_date(self, di):
        return self.dates[di]

    def _adj_shares(self, di, ti, last_shares, last_price):
        assert ti == 0
        current_price = self._get_current_price(di, ti)
        true_shares = last_shares * last_price / current_price
        true_shares[~np.isfinite(true_shares)] = 0.
        return true_shares.astype(np.int32)


    def log_diony_hold(self, di, ti, hold):
        
        assert self.current_time is None or self.current_time == (di, ti)
        if hold is None:
            self.expected_shares = copy.deepcopy(self.current_book.shares)
            self.current_time = (di, ti)
            return
        
        self.expected_shares = self.current_book.book_size * hold / self._get_current_price(di, ti)
        self.expected_shares[~np.isfinite(self.expected_shares)] = 0.
        self.expected_shares = self.expected_shares.astype(np.int32)
        logging.info(f'before log_diony_hold, ({di}, {ti}), abs of expected_shares: {np.sum(np.abs(self.expected_shares))}')
        for trading_constraint in self.trading_constraints:
            self.expected_shares = trading_constraint.correct_shares(
                di, ti,
                self.current_book,
                self.expected_shares
            )
        self.current_time = (di, ti)
        logging.info(f'after log_diony_hold, ({di}, {ti}), abs of expected_shares: {np.sum(np.abs(self.expected_shares))}')


    def get_pos(self, di, ti):



        assert self.current_time == (di, ti)
        return self.expected_shares

    def get_weight(self, di, ti):



        if self.get_weight_ret_shares:
            return self.get_pos(di, ti)
        assert self.current_time == (di, ti)
        weight = self.expected_shares * self._get_current_price(di, ti)
        weight = weight / self.current_book.book_size
        weight[~np.isfinite(weight)] = 0.
        return weight

    def log_status(self, di, ti, book_status):




        self.current_book.update(book_status)
        if di is None or ti is None:
            self.current_time = None
        else:
            self.current_time = (di, ti)


class DailyDionysios(DionysiosBase):
    _REQURIED_PARAMS = [
        DionysiosConst.UNIV_TYPE, DionysiosConst.UNIV_CONFIG,
    ]
    _OPTIONAL_PARAMS = [
        DionysiosConst.BOOK_INFO,
        DionysiosConst.DEFAULT_DAILY_TRADE_CONSTRAINT,
        DionysiosConst.GETWEIGHT_RET_SHARES,
        DionysiosConst.STATIC_BOOK,
    ]

    def _load_book(self, init_book_info = {}):
        book_size = init_book_info.get(*DionysiosConst.BOOK_SIZE)
        current_book = Namespace(
            book_size = book_size,
            shares = None,
        )
        return current_book

    def _load_udata(self):
        udata = Namespace()
        # Price paths can be configured via univ_config if needed
        prev_close_path = self.univ_config.get("prev_close_path", "BaseData/close_prev.npy")
        close_path = self.univ_config.get("close_path", "BaseData/close.npy")
        udata["prev_close"] = self.univ.load(prev_close_path)
        udata["close"] = self.univ.load(close_path)
#        udata["zdt"] = self.univ.get_zdt()
        udata["zdt"] = self.univ.get_zdt() & self.univ.get_open_zdt()
        udata["index_ret"] = self.univ.index_ret
        udata["index_weight"] = self.univ.get_index_weight(self.univ.index)
        return udata

    def _get_current_price(self, di, ti):
        if self.static_book:
            return 1e-10
        date_di = self._date_to_di(di)
#        return self.udata.prev_close[date_di]
        #当天计算的是明天的持仓，所以用当天的close
        return self.udata.close[date_di]
    
    # 今天收盘后的book
    def _set_current_book(self, di, ti):
        assert self.expected_shares is not None, \
            "please log diony hold, or log status first to let dionysios know about your shares"
        date_di = self._date_to_di(di)
        true_shares = copy.deepcopy(self.expected_shares)

        logging.info(f'before adj, true shares: {np.sum(np.abs(true_shares))}')
        if self.current_book.shares is not None:
            # 如果今天zdt, 则今天的实际share等于昨天的share
            prev_zdt = self.udata.zdt[date_di - 1]
            true_shares[prev_zdt] = self.current_book.shares[prev_zdt]

        logging.info(f'after prev_zdt, true shares: {np.sum(np.abs(true_shares))}')
        if not self.static_book:

#            last_price = self.udata.close[date_di - 1]
            last_price = self.udata.close[date_di]
            true_shares = self._adj_shares(di, ti, true_shares, last_price)


#            index_ret = self.udata.index_ret[date_di - 2]
            index_ret = self.udata.index_ret[date_di - 1]
#            book_size = self.current_book.book_size * (1 + index_ret.item())
            book_size = self.current_book.book_size * 1.0
        else:
            book_size = self.current_book.book_size
        logging.info(f'after adj, true shares: {np.sum(np.abs(true_shares))}')
        current_book = Namespace(
            book_size = book_size,
            shares = true_shares,
        )
        self.current_book = current_book

    def get_diony_status(self, di, ti):
        if self.current_time != (di, ti):
            self._set_current_book(di, ti)
            self.current_time = (di, ti)


        book_weight = Namespace(
            last_shares = copy.deepcopy(self.current_book.shares),
            trade_which = np.ones_like(self.current_book.shares),
        )
        self.current_book['weight'] = book_weight
        self.current_book['formula_data'] = {}
        lower_bound = upper_bound = None
        for trading_constraint in self.trading_constraints:
            lower_bound, upper_bound = trading_constraint.get_range(
                di, ti,
                self.current_book,
                (lower_bound, upper_bound)
            )

        current_price = self._get_current_price(di, ti)
        last_hold = self.current_book.weight.last_shares * current_price / self.current_book.book_size
        last_hold[~np.isfinite(last_hold)] = 0.
        logging.info(f'last hold with close: {np.sum(np.abs(last_hold))}')
        if lower_bound is not None:
            if not isinstance(lower_bound, np.ndarray):
                lower_bound = np.array(lower_bound)
            lower_bound = lower_bound.astype(np.float32)
            lower_bound[lower_bound == -INF_SHARES] = np.NAN
            lower_bound = lower_bound * current_price / self.current_book.book_size
#            lower_bound[~np.isfinite(lower_bound)] = -1.
            lower_bound[~np.isfinite(lower_bound)] = 0
            if lower_bound.ndim == 0:
                lower_bound = lower_bound.item()
        if upper_bound is not None:
            if not isinstance(upper_bound, np.ndarray):
                upper_bound = np.array(upper_bound)
            upper_bound = upper_bound.astype(np.float32)
            upper_bound[upper_bound == INF_SHARES] = np.NAN
            upper_bound = upper_bound * current_price / self.current_book.book_size
            upper_bound[~np.isfinite(upper_bound)] = 1.
            if upper_bound.ndim == 0:
                upper_bound = upper_bound.item()
        
        trade_which = self.current_book.weight.trade_which
        if isinstance(current_price, np.ndarray):
            trade_which = trade_which * np.isfinite(current_price)
        res = Namespace(
            last_hold = last_hold,
            lower_bound = lower_bound,
            upper_bound = upper_bound,
            book = self.current_book.book_size,
            total_book = self.current_book.total_book,
            trade_which = trade_which,
            formula_data = self.current_book.formula_data,
        )
        
        return res


