import torch
from .transform import Transform


class SampleTransform(Transform):
    def __init__(self, sample_rate, device, shape = None):
        self.shape = shape
        self.sample_rate = sample_rate
        self.device = device
        if self.shape is not None:
            self.mask = torch.rand(self.shape, device = self.device) < self.sample_rate

    def __call__(self, input):
        if self.shape is None:
            self.shape = input.shape
            self.mask = torch.rand(self.shape, device = self.device) < self.sample_rate
        return input[self.mask]
