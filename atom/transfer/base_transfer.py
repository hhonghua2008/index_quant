



import torch
from collections import OrderedDict
from atom.utils.atom_logger import get_logger


logger = get_logger()

class TransferBASE:
    def __init__(self):
        pass

    def execute(self, state_dict):
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k] = v
        return new_state_dict
