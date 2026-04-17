import torch
from .transform import Transform


class SignedLog1pTransform(Transform):
    def __call__(self, input):
        return torch.sign(input) * torch.log1p(abs(input))
