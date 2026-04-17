



import abc
from typing import Any
from atom.runner.constants import RunnerConst
from atom.utils.common import ConstValue


class RunnerBase(abc.ABC):




    
    def __init__(self, local_rank, env, args):
        self.is_the_select_device = \
                local_rank == RunnerConst.DEFAULT_WORLD_RANK.value
        self.output_dir = 'output'

    @abc.abstractmethod
    def run(self, mode: str) -> Any:
        raise NotImplementedError

