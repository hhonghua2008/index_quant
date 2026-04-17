from .transform import Transform
from rama.utils.stats import fillnf


class FillnfTransform(Transform):
    def __init__(self, val):
        self.val = val 

    def __call__(self, input):
        return fillnf(input, self.val)
