


import torch.optim.lr_scheduler as lr_scheduler
from atom.utils.atom_logger import get_logger
from atom.utils.common import ConstTuple, ConstValue


logger = get_logger()


class LRSchedulerConst:
    TYPE = ConstTuple("type", None)
    WARMUP_EPOCHS = ConstTuple("warmup_epochs", 0)

    METRIC = ConstTuple("metric", None)

    T_MAX = ConstTuple("T_max", 0)
    LR_LAMBDa = ConstValue("lr_lambda")


class NullLRScheduler:
    def __init__(self, **kwargs):
        pass

    def warmup(self):
        pass

    def step(self, summary):
        pass

    def state_dict(self):
        return None

    def load_state_dict(self, state_dict):
        pass


class LRSchedulerBase:
    pass
