import torch
from .transform import Transform


class MaskTransform(Transform):
    def __init__(self, mask, val):
        self.mask = mask
        self.val = val

    def __call__(self, input):
        return torch.where(
            self.mask.to(input.device), input, input.new_tensor(self.val)
        )
