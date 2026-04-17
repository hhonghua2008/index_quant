import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from . import distributed as dist_utils


INF = float("INF")
NAN = float("NAN")

def fillnf(input, value):
    return torch.nan_to_num(input, nan = value, posinf = value, neginf = value)

def fillna(input, value):
    return torch.nan_to_num(input, nan = value)

def fill(input, value, new_value):
    return torch.where(input == value, input.new_tensor(new_value), input)

def shift(input, delay, fill = NAN):
    if delay < 0:
        out = torch.full_like(input, fill)
        out[..., :delay] = input[..., -delay:]
    elif delay > 0:
        out = torch.full_like(input, fill)
        out[..., delay:] = input[..., :-delay]
    elif delay == 0:
        return input
    else:
        raise ValueError(f'Unknown delay {delay}')
    return out

def zscore(input, dim = None):
    if dim is None:
        s, m = torch.std_mean(input, unbiased = False)
    else:
        s, m = torch.std_mean(input, dim = dim, keepdim = True, unbiased = False)
    return (input - m) / s


def corrcoef(x, y, dim = None):
    if dim is None:
        return torch.mean(zscore(x) * zscore(y))
    else:
        return torch.mean(zscore(x, dim = dim) * zscore(y, dim = dim), dim = dim)


nanmean = torch.nanmean


def nanstdmean(input, dim = None, **kwargs):
    if dim is None:
        mean = nanmean(input)
    else:
        mean = nanmean(input, dim = dim, keepdim = True)
    std = nanmean((input - mean) ** 2, dim = dim, **kwargs) ** 0.5
    return std, mean


def nanstd(input, *args, **kwargs):
    return nanstdmean[0]


def nanzscore(input, dim = None):
    if dim is None:
        std, mean = nanstdmean(input)
    else:
        std, mean = nanstdmean(input, dim = dim, keepdim = True)
    return (input - mean) / std


def reduce_mean(input):
    mean = dist_utils.all_reduce(input) / dist_utils.get_world_size()
    return mean


def distmean(input, *args, **kwargs):
    mean = dist_utils.all_reduce(input.mean(*args, **kwargs)) / dist_utils.get_world_size()
    return mean


def diststdmean(input, *args, **kwargs):
    mean = dist_utils.all_reduce(input.mean(*args, **kwargs)) / dist_utils.get_world_size()
    var = dist_utils.all_reduce(((input - mean) ** 2.0).mean(*args, **kwargs)) / dist_utils.get_world_size()
    std = var ** 0.5
    return std, mean


def distzscore(input, dim = None):
    if dim is not None:
        std, mean = diststdmean(input, dim = dim, keepdim = True)
    else:
        std, mean = diststdmean(input)
    out = torch.where((abs(std) < abs(mean) * 1e-6) | (abs(std) < 1e-6), 0, (input-mean) / std)
    return out

