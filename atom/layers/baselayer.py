



import torch.nn as nn

from atom.utils.common import ConstTuple
from atom.utils.common import set_required_params


class BaseLayerConst():
    DEVICE = ConstTuple("device", None)
    NAME = ConstTuple("name", None)
    GROUP = ConstTuple("group", "default")
    IS_CS = ConstTuple("is_cs", False)
    IN_NODE = ConstTuple("in_node", None)
    OUT_NODE = ConstTuple("out_node", None)


class BaseLayer(nn.Module):


















    _REQUIRED_PARAMS = [
        BaseLayerConst.DEVICE,
        BaseLayerConst.NAME]

    def __init__(self, **kwargs):
        super(BaseLayer, self).__init__()
        set_required_params(self, kwargs, BaseLayer._REQUIRED_PARAMS)
        self.group = kwargs.get(
            BaseLayerConst.GROUP.name, BaseLayerConst.GROUP.value)
        self.is_cs = kwargs.get(BaseLayerConst.IS_CS.name,
                BaseLayerConst.IS_CS.value)
        self.in_node = kwargs.get(BaseLayerConst.IN_NODE.name, BaseLayerConst.IN_NODE.value)

        self.out_node = kwargs.get(BaseLayerConst.OUT_NODE.name, self.in_node)
        self.multi_input_available = False
        self.graph_input = False

    def forward(self, x):
        raise NotImplementedError

