



import torch
import torch.nn as nn

from atom.utils.common import ConstTuple


class ActivationConst():

    DICE_DIM_2 = ConstTuple("dim_2", 2)
    DICE_DIM_3 = ConstTuple("dim_3", 3)
    DICE_EMD_SIZE = ConstTuple("emb_size", None)
    DICE_DIM = ConstTuple("dim", 3)
    EPSILON = ConstTuple("epsilon", 1e-8)

    RELU_INPLACE = ConstTuple("inplace", True)

    ELU_INPLACE = ConstTuple("inplace", True)
    ELU_ALPHA = ConstTuple("alpha", 1.0)

    LEAKYRELU_INPLACE = ConstTuple("inplace", True)
    LEAKYRELU_SLOPE = ConstTuple("negative_slope", 0.01)

    PRELU_NUM_PARAM = ConstTuple("num_parameters", 1)
    PRELU_INPUT = ConstTuple("init", 0.25)


class _ActivationPlaceHolder():



    def __init__(self, **kwargs):
        pass

    def forward(self, input):
        raise NotImplementedError


class ActivationBase(nn.Module):



    def __init__(self, **kwargs):
        super(ActivationBase, self).__init__()
        self._activation = _ActivationPlaceHolder(**kwargs)

    def forward(self, x):
        return self._activation.forward(x)


class Identity(ActivationBase):

    def __init__(self, **kwargs):
        super(Identity, self).__init__(**kwargs)

    def forward(self, x):
        return self._activation.forward(x)


class ReLU(ActivationBase):



    def __init__(self, **kwargs):
    

        super(ReLU, self).__init__(**kwargs)
        inplace = kwargs.get(ActivationConst.RELU_INPLACE.name,
                            ActivationConst.RELU_INPLACE.value)
        self._activation = nn.ReLU(inplace)


class Sigmoid(ActivationBase):



    def __init__(self, **kwargs):
    

        super(Sigmoid, self).__init__(**kwargs)
        self._activation = nn.Sigmoid()

class Tanh(ActivationBase):



    def __init__(self, **kwargs):
    

        super(Tanh, self).__init__(**kwargs)
        self._activation = nn.Tanh()




