



import torch
import torch.nn as nn

from atom.utils.common import ConstTuple

class PredictConst():
    DEVICE = ConstTuple("device", None)
    USE_BIAS = ConstTuple("use_bias", True)
    DIM = ConstTuple("dim", None)


class PredictBase(nn.Module):




    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        super(PredictBase, self).__init__()
        for param in self._REQUIRED_PARAMS:
            if param not in kwargs:
                raise ValueError(
                    f"{param} param is required for predict layer init")
        self.use_bias = kwargs.get(
            PredictConst.USE_BIAS.name, PredictConst.USE_BIAS.value)

        if self.use_bias:
            self.bias = nn.Parameter(torch.zeros((1,)))
        else:
            self.bias = torch.tensor(0)

    def forward(self, x):
        raise NotImplementedError


class Binary(PredictBase):



    def __init__(self, **kwargs):
        super(Binary, self).__init__(**kwargs)

    def forward(self, x):
        output = x
        if self.use_bias:
            output += self.bias
        return torch.sigmoid(output)


class Regression(PredictBase):



    def __init__(self, **kwargs):
        super(Regression, self).__init__(**kwargs)

    def forward(self, x):
        output = x
        if self.use_bias:
            output += self.bias
        return output


class MultiClass(PredictBase):

    _REQUIRED_PARAMS = [PredictConst.DIM.name]

    def __init__(self, **kwargs):
        super(MultiClass, self).__init__(**kwargs)
        for param in self._REQUIRED_PARAMS:
            if param not in kwargs:
                raise ValueError(f"{param} param is required")
        self.dim = kwargs[PredictConst.DIM.name]
        self.softmax = torch.nn.Softmax(self.dim)

    def forward(self, x):
        output = x
        if self.use_bias:
            output += self.bias
        return self.softmax(output)



