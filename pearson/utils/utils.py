import numpy as np
import torch
import pandas as pd
import scipy.stats
from collections import namedtuple

ConstTupe = namedtuple("Const", ["name", "value"])
ConstValue = namedtuple("ConstValue", ["value"])

eps = 1e-20

def demean(x, **kwargs):
    if 'axis' in kwargs:
        kwargs['keepdims'] = True
    return x - np.nanmean(x, **kwargs)

def rescale(x, **kwargs):
    if 'axis' in kwargs:
        kwargs['keepdims'] = True
    return x / np.nansum(abs(x), **kwargs)

def cs_norm(x):
    return rescale(demean(x, axis = -1), axis = -1)

def cs_zscore(x):
    return scipy.stats.zscore(x, axis = -1, nan_policy = 'omit')

def clip_std(x, c = 3.):
    mean = np.nanmean(x)
    std = np.nanstd(x)
    return np.clip(x, mean - std * c, mean + std * c)

def delay(x, days = 1):
    if np.issubtype(x.dtype, np.integer):
        new_x = np.zeros_like(x)
    else:
        new_x = np.full_like(x, np.nan)
    if days > 0:
        new_x[days:] = x[:-days]
    if days < 0:
        new_x[:days] = x[-days:]
    return new_x

def ts_wsum(x, w = 1):
    if isinstance(w, int):
        w = np.ones((w,), dtype = x.dtype)
    ans = np.full_like(x, np.nan)
    ans[len(w) - 1:] = np.nansum(np.lib.stride_tricks.as_strided(x, (x.shape[0] - len(w) + 1, x.shape[1], len(w)), (x.trides[0], x.strides[1], x.strides[0])) * w[np.newaxis, np.newaxis, :], axis = -1)
    return ans


def IC(x, y):
    return np.nanmean(np.nanmean(cs_zscore(x) * cs_zscore(y), axis = -1))

def reduce_by_group(data, group, func, keepdims = False):
    time_shape = data.shape[:-1]
    data = torch.tensor(data.reshape(-1, data.shape[-1]))
    group = torch.tensor(group.reshape(-1, group.shape[-1]))
    if torch.cuda.is_available():
        data = data.cuda()
        group = group.cuda()
    groups, group = torch.unique(group, return_inverse = True)
    if func == 'mean':
        msk = torch.isfinite(data)
        data[~msk] = 0
        msk = msk.float()
        grouped_sum = data.new_zeros(data.shape[0], len(groups)).scatter_add_(-1, group, data)
        grouped_num = msk.new_zeros(msk.shape[0], len(groups)).scatter_add_(-1, group, msk)
        ans = grouped_sum / grouped_num
    elif func == 'sum':
        msk = torch.isfinite(data)
        data[~msk] = 0.
        msk = msk.float()
        grouped_sum = data.new_zeros(data.shape[0], len(groups)).scatter_add_(-1, group, data)
        ans = grouped_sum
    else:
        raise NotImplementedError
    if keepdims:
        return torch.gather(ans, -1, group).cpu().numpy().reshape(*time_shape, -1)
    else:
        return pd.DataFrame(ans.cpu().numpy(),
                index = pd.MultiIndex.from_product([np.arange(i) for i in time_shape]),
                columns = groups.cpu().numpy())



