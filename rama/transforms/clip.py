import torch
from .transform import Transform


class ClipTransform(Transform):
    def __init__(self, min, max):
        self.min = min
        self.max = max

    def __call__(self, input):
        return torch.clip(input, input.new_tensor(self.min), input.new_tensor(self.max))
