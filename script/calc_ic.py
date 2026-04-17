import os, sys
import torch
import json
import itertools
import numpy as np
import pandas as pd

sys.path.insert(0, ".")

import pearson
from pearson.utils import cs_zscore
from pearson.meta.meta import DailyUniv


def get_ic_magi(univ, label, sig, weight = None):
    filters = ['meta > -np.inf', 'meta > np.nanmean(meta, axis = -1, keepdims = True)', 'meta < np.nanpercentile(meta, 20, axis = -1, keepdims = True)', 'meta > np.nanpercentile(meta, 80, axis = -1, keepdims = True)']
    ic_magi = univ.ic_magi(sig.values, label.values, filters = filters, weight = weight.values)
    ic_magi = pd.DataFrame(ic_magi.values, columns = ['ic', 'ic+', 'ic20_neg', 'ic20_pos'], index = sig.index)
    return ic_magi


def get_ic(univ, meta, standard_idx, target, mask):
    meta = meta.reindex(standard_idx, columns = univ.tickers)
    ret = target.reshape([-1, meta.shape[-1]])

    ic = get_ic_magi(univ, ret, meta.values, standard_idx, mask)

    daily_ic = ic.reset_index().groupby('level_0').mean()[['ic', 'ic+', 'ic20_neg', 'ic20_pos']]
    daily_ic = pd.DataFrame(daily_ic.values, index = daily_ic.index, columns = ['ic', 'ic+', 'ic20_neg', 'ic20_pos'])

    return ic, daily_ic


if __name__ == '__main__':
    upath = './stock_data/usim_test/'
    start_date = 20100501
    end_date = 20221230
    start_idx = 2800
    end_idx = 3080
    signal_path = './output/predictions/signal.csv'
    label_path = './stock_data/features/daily_label/label.npy'
    mask_path = './stock_data/features/daily_label/valid.npy'

    univ = DailyUniv(upath, start_date = start_date, end_date = end_date)

    dates = univ.dates[start_idx:end_idx]

    signal = pd.read_csv(signal_path, index_col = [0])

    label = np.load(label_path, allow_pickle = True)[start_idx:, :, 0]

    label = pd.DataFrame(label, index = signal.index, columns = signal.columns)

    mask = np.load(mask_path, allow_pickle = True)[start_idx:, :]
    mask = pd.DataFrame(mask, index = signal.index, columns = signal.columns)

    ic = get_ic_magi(univ, label, signal, mask)

    print(ic)



