


import numpy as np
import pandas as pd
import copy


from collections import namedtuple
from pearson.utils.UsimUniverse import UsimTradingDays


ConstTuple = namedtuple("Const", ["name", "value"])
ConstValue = namedtuple("ConstValue", ["value"])


class Namespace(dict):



    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __getattr__(self, key):
        if key not in self:
            return None
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, d):
        self.__dict__.update(d)


def get_subclass_by_name(cls, name):
    def _get_subclass_by_name(cls, name):
        sub_class_list = cls.__subclasses__()
        for clss in sub_class_list:
            if clss.__name__ == name:
                return clss
            clss = _get_subclass_by_name(clss, name)
            if clss is not None:
                return clss
        return None
    clss = _get_subclass_by_name(cls, name)
    if clss is None:
        raise NotImplementedError(f"base:{cls.__name__}, sub-class-name: {name}")
    return clss


def set_params(obj, kwargs, required_params, optional = True):
    for k in required_params:
        if k.name not in kwargs and not optional:
            raise ValueError(f"{k.name} is required for {obj.__class__}")
        setattr(obj, k.name, kwargs.get(*k))


def get_offset_tradingdate(this_date, udata_path, offset = 0, uname = 'univequity'):
    trading_days = UsimTradingDays(udata_path, name = uname).load().days
    this_date_index = len(trading_days[trading_days < this_date])
    return trading_days[this_date_index + offset]


def rolling_mean(data, window = 1, idx_of_cs = -1):
    result = []
    for i in range(0, len(data)):
        start_idx = max(0, i - window + 1)
        tmp_data = data[start_idx: i + 1]
        tmp_data = np.nanmean(tmp_data, axis = 0)
        result.append(tmp_data)
    result = np.stack(result, axis = 0)
    return result


def rolling_pad(data, valid, zdt, idx_of_cs = -1):

    if zdt is None:
        return data
    data = copy.deepcopy(data)
    shape = data.shape
    if len(shape[:idx_of_cs]) != 1:
        data = data.reshape(-1, *shape[idx_of_cs:])
        zdt = zdt.reshape(-1, *shape[idx_of_cs:])
        valid = valid.reshape(-1, *shape[idx_of_cs:])

    data[0][zdt[0]] = np.nan
    result = [data[0]]
    for i in range(1, len(data)):
        temp_data = data[i]
        chooser = valid[i] & zdt[i]
        temp_data[chooser] = result[-1][chooser]
        result.append(temp_data)
    result = np.stack(result, axis = 0)
    if len(shape[:idx_of_cs]) != 1:
        result = result.reshape(*shape)
    return result

















def fillna(source_data, fill_value = None, idx_of_cs = -1):



    if fill_value is None:
        fill_value = np.nanmean(source_data, axis = idx_of_cs, keepdims = True)
    return np.where(np.isfinite(source_data), source_data, fill_value)


def apply_valid(data, valid, set_invalid = 0., fill_value = None, idx_of_cs = -1):
    data = data.copy()
    data[~valid] = np.nan
    data = fillna(data, fill_value = fill_value, idx_of_cs = -1)
    data[~valid] = set_invalid
    return data


def hold_to_real_1d(holding, last_holding, tvr_value, capital, zdt, valid, tvr_limit=0.05):
    sell_bar = -tvr_limit
    buy_bar = tvr_limit


    tvr = holding - last_holding
    tvr = tvr / (tvr_value / capital)
    tvr[~np.isfinite(tvr)] = 0.
    tvr[tvr < sell_bar] = sell_bar
    tvr[tvr > buy_bar] = buy_bar
    tvr = tvr * (tvr_value / capital)
    tvr[~np.isfinite(tvr)] = 0.
    temp_holding = tvr + last_holding
    temp_holding[zdt] = last_holding[zdt]
    temp_holding[~valid] = holding[~valid]
    return temp_holding


def hold_to_real(init_holding, holding, tvr_value, capital, zdt, valid, tvr_limit=0.05):
    last_holding = init_holding
    new_holding = []
    for di in range(0, len(holding)):
        temp_holding = hold_to_real_1d(
            holding[di], last_holding,
            tvr_value[di], capital, zdt[di], valid[di], tvr_limit=tvr_limit
        )
        new_holding.append(temp_holding)
        last_holding = temp_holding

    return np.stack(new_holding, axis = 0)


