import torch
import itertools
from .transform import Transform
from rama.utils.stats import nanstdmean, nanzscore, diststdmean


class ZscoreTransform(Transform):
    def __init__(self, input):
        std, mean = nanstdmean(input[torch.isfinite(input)])
        return (input - mean) / std


class FixedZscoreTransform(Transform):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
        self.mean_std_iter = itertools.cycle(zip(self.mean, self.std))

    def __call__(self, input):
        mean, std = next(self.mean_std_iter)
        return (input - mean) / std


class CsZscoreTransform(Transform):
    def __call__(self, input):
        return nanzscore(input, 0)


class DistZscoreTransform(Transform):
    def __call__(self, input):
        std, mean = diststdmean(input[torch.isfinite(input)].clone())
        return (input - mean) / std
