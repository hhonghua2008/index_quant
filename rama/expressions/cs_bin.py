import torch
from .base import *


class CsBinFunctor(Expression):
    def __init__(self, input: Expression, other_key: Expression, bins: int = None):
        self.input = input
        self.other_key = other_key
        self.bins = IntParameter(bins)

    def __call__(self, input_dict):
        input = self.input(input_dict)
        other_key = self.other_key(input_dict)
        broadcast_idx = input_dict['broadcast_idx'][(input.shape, other_key.shape)]
        other_key = other_key.flattern()[broadcast_idx].contiguous().reshape(input.shape)
        groups = torch.argsort(torch.sort(other_key, dim = 0, stable = True)[1], dim = 0)
        groups = (groups / groups.shape[0] * self.bins.value).long()
        return self.compute(self.input(input_dict), groups)

    def compute(self, input: torch.Tensor, other_key: torch.Tensor):
        raise NotImplementedError


    @classmethod
    def virtual(cls):
        return True


class CsBinSum(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinMean(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinStd(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinMin(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinMax(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinZscore(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinDemean(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinMinmaxNorm(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinCv(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinRatio(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinLogSoftmax(CsBinFunctor):
    def compute(self, input, other_key):
        pass

class CsBinLogSoftmin(CsBinFunctor):
    def compute(self, input, other_key):
        pass

