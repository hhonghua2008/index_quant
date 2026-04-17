



import torch

from atom.utils.common import ConstTuple
from torch.optim.optimizer import Optimizer


class OptimConst():
    PARAMS = ConstTuple("params", None)
    LR = ConstTuple("lr", 0.01)
    LR_DECAY = ConstTuple("lr_decay", 0)
    MOMENTUM = ConstTuple("momentum", 0)
    DAMPENING = ConstTuple("dampening", 0)
    WEIGHT_DECAY = ConstTuple("weight_decay", 0)
    NESTEROV = ConstTuple("nesterov", False)
    BETAS = ConstTuple("betas", (0.9, 0.999))
    EPS = ConstTuple("eps", 1e-08)
    AMSGRAD = ConstTuple("amsgrad", False)
    ADAM = ConstTuple("adam", False)
    ALPHA = ConstTuple("alpha", 0.99)
    CENTERED = ConstTuple("centered", False)


class _OptimizePlaceHolder():



    def __init__(self, **kwargs):
        pass

    def step(self, closure = None):
        raise NotImplementedError

    def state_dict(self):
        raise NotImplementedError

    def load_sate_dict(self, state_dict):
        raise NotImplementedError

    def zero_grad(self):
        raise NotImplementedError

    def backward(self):
        raise NotImplementedError


class OptimizerBase():




    def __init__(self, **kwargs):
        self.optim = _OptimizePlaceHolder(**kwargs)

















class SGD(OptimizerBase):











    _REQUIRED_PARAMS = [
        OptimConst.PARAMS.name,
        OptimConst.LR.name]

    def __init__(self, **kwargs):
        params = {}
        for param in self._REQUIRED_PARAMS:
            if param not in kwargs:
                raise ValueError(f"{param} param is required for SGD init")
            params[param] = kwargs[param]
        param_list = [
            OptimConst.MOMENTUM, OptimConst.DAMPENING,
            OptimConst.WEIGHT_DECAY, OptimConst.NESTEROV]
        for param in param_list:
            name = param.name
            params[name] = kwargs.get(name, param.value)
        self.optim = torch.optim.SGD(**param)


class Adam(OptimizerBase):















    _REQUIRED_PARAMS = [
        OptimConst.PARAMS.name]

    def __init__(self, **kwargs):
        params = {}
        for param in self._REQUIRED_PARAMS:
            if param not in kwargs:
                raise ValueError(f"{param} param is required for Adam init")
            params[param] = kwargs[param]
        lr_name = OptimConst.LR.name
        if lr_name in kwargs:
            params[OptimConst.LR.name] = kwargs[lr_name]
        param_list = [
            OptimConst.BETAS, OptimConst.EPS,
            OptimConst.WEIGHT_DECAY, OptimConst.AMSGRAD]
        for param in param_list:
            name = param.name
            params[name] = kwargs.get(name, param.value)
        self.optim = torch.optim.Adam(**params)


