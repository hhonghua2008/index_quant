import numpy as np
import torch

INF = float("INF")
NAN = float("NAN")

def fillnf(input, value):
    return torch.nan_to_num(input, nan = value, posinf = value, neginf = value)


def zscore(input, dim = None):
    if dim is None:
        s, m = torch.std_mean(input, unbiased = False)
    else:
        s, m = torch.std_mean(input, dim = dim, keepdim = True, unbiased = False)
    return (input - m) / s


nanmean = torch.nanmean

def nanstdmean(input, dim = None, **kwargs):
    if dim is None:
        mean = nanmean(input)
    else:
        mean = nanmean(input, dim = dim, keepdim = True)
    std = nanmean((input - mean) ** 2, dim = dim, **kwargs) ** 0.5
    return std, mean


def nanzscore(input, dim = None):
    if dim is None:
        std, mean = nanstdmean(input)
    else:
        std, mean = nanstdmean(input, dim = dim, keepdim = True)
    return (input - mean) / std


class BaseMetric:
    def __init__(self):
        pass

    def __call__(self, pred):
        raise NotImplementedError


class ICMetric(BaseMetric):
    def __init__(self, label):
        self.label = zscore(label)

    def __call__(self, pred):
        score = torch.mean(self.label * zscore(pred))
#        score = torch.mean(self.label * pred)
        score = fillnf(score, 0)
        return abs(score).item()
#        return score.item()



ret = np.load('stock_data/usim/pct_chg.npy')
pred = np.load('stock_data/usim/high.npy')
valid = np.load('stock_data/usim/valid.npy')

ret = torch.tensor(ret)

pred = torch.tensor(pred)
pred = torch.sign(pred)
pred = torch.tensor(np.where(valid, 1, np.nan))
pred = nanzscore(pred, 1)
pred = fillnf(pred, 0)

ret_mask = torch.isfinite(ret)

ret = ret[ret_mask]
pred = pred[ret_mask]

ic = ICMetric(ret)(pred)
print(ic)

