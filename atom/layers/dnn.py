



import torch.nn as nn
import math

from atom.layers.baselayer import BaseLayer
from atom.layers.activation import ActivationBase

from atom.utils.common import ConstTuple
from atom.utils.common import get_subclass_by_name


class DnnConstant():

    INPUT_DIM = ConstTuple("input_dim", None)
    HIDDEN_UNITS = ConstTuple("hidden_units", None)

    WEIGHT = ConstTuple("weight", None)
    NAME = ConstTuple("name", None)
    TYPE = ConstTuple("type", None)
    ACTIVATION = ConstTuple(
        "activation", {
            "name": "dnn_active",
            "type": "ReLU",
            "inplace": True,
            "dice_dim": 3})
    DROPOUT_RATE = ConstTuple("dropout_rate", None)
    BIAS = ConstTuple("bias", None)
    USE_BN = ConstTuple("use_bn", None)
    INIT_MEAN = ConstTuple("init_mean", 0)
    INIT_STD = ConstTuple("init_std", 1e-4)
    INIT = ConstTuple("init", "normal")
    NORM_INIT = ConstTuple("normal", None)
    KAIMING_INIT = ConstTuple("kaiming_normal", None)
    XAVIER_INIT = ConstTuple("xavier_normal", None)










class DNN(BaseLayer):





















    _REQUIRED_PARAMS = [DnnConstant.HIDDEN_UNITS.name,
                        DnnConstant.INPUT_DIM.name]

    def __init__(self, **kwargs):
        super(DNN, self).__init__(**kwargs)
        for param in self._REQUIRED_PARAMS:
            if param not in kwargs:
                raise ValueError(f"{param} param is required for dnn layer")

        if len(kwargs[DnnConstant.HIDDEN_UNITS.name]) == 0:
            raise ValueError("hidden_units is empty")

        self.dropout_rate = kwargs.get(
            DnnConstant.DROPOUT_RATE.name, DnnConstant.DROPOUT_RATE.value)
        self.dropout = nn.Dropout(float(self.dropout_rate))
        self.use_bn = kwargs.get(
            DnnConstant.USE_BN.name, DnnConstant.USE_BN.value)
        self.bias = kwargs.get(
            DnnConstant.BIAS.name, DnnConstant.BIAS.value)

        hidden_units = [kwargs[DnnConstant.INPUT_DIM.name]] \
                + kwargs[DnnConstant.HIDDEN_UNITS.name]
        self.output_dim = hidden_units[-1]
        self.linears = nn.ModuleList(
            [nn.Linear(hidden_units[i], hidden_units[i + 1], bias = self.bias)
            for i in range(len(hidden_units) - 1)])

        if self.use_bn:
            self.bn = nn.ModuleList(
                [nn.BatchNorm1d(hidden_units[i + 1])
                for i in range(len(hidden_units) - 1)])
        else:
            self.bn = nn.ModuleList()

        activation = kwargs.get(
            DnnConstant.ACTIVATION.name.lower(), DnnConstant.ACTIVATION.value)
        self.activation_layers = nn.ModuleList(
            [get_subclass_by_name(ActivationBase, activation[
                DnnConstant.TYPE.name])(
                    emb_size = hidden_units[i + 1], **activation)
            for i in range(len(hidden_units) - 1)])

        if kwargs.get(*DnnConstant.INIT) == DnnConstant.NORM_INIT.name:
            for name, tensor in self.linears.named_parameters():
                if DnnConstant.WEIGHT.name in name:
                    nn.init.normal_(
                        tensor, mean = DnnConstant.INIT_MEAN.value,
                        std = DnnConstant.INIT_STD.value)
        elif kwargs.get(*DnnConstant.INIT) == DnnConstant.KAIMING_INIT.name:
            pass
        elif kwargs.get(*DnnConstant.INIT) == DnnConstant.XAVIER_INIT.name:
            for name, tensor in self.linears.named_parameters():
                if DnnConstant.WEIGHT.name in name:
                    nn.init.xavier_normal_(
                        tensor, gain = nn.init.calculate_gain('relu'))
        else:
            raise NotImplementedError(
                f"Initialization method: {kwargs.get(*DnnConstant.INIT)} has not been implemented")


        self.to(self.device)

    def forward(self, inputs):
        deep_input = inputs
        if self.use_bn:
            for linear, bn, act in zip(self.linears, self.bn, self.activation_layers):
                fc = linear(deep_input)
                fc = bn(fc.transpose(1, -1)).transpose(1, -1)
                fc = act(fc)
                fc = self.dropout(fc)
                deep_input = fc
        else:
            for linear, act in zip(self.linears, self.activation_layers):
                fc = linear(deep_input)
                fc = act(fc)
                fc = self.dropout(fc)
                deep_input = fc
        return deep_input

