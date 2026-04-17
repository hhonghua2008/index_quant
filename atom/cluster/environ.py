



import os
import torch

from atom.utils.common import ConstTuple
from atom.utils.common import get_usable_port
from atom.utils.common import set_required_params


class EnvironConst:
    RANK = ConstTuple("RANK", None)
    GPUS = ConstTuple("gpus", None)
    TASKS = ConstTuple("tasks", None)
    BACKEND = ConstTuple("backend", "nccl")
    LOCAL_RANK = ConstTuple("local_rank", None)

    WORLD_SIZE = ConstTuple("WORLD_SIZE", None)
    WORLD_RANK = ConstTuple("WORLD_RANK", None)
    DEVICE_MAP = ConstTuple("device_map", None)
    CUDA_VISIBLE_DEVICES = ConstTuple(
        "CUDA_VISIBLE_DEVICES", "NotSet")
   

    MASTER_ADDR = ConstTuple("master_addr", "sagi332")

    NODE_SIZE = ConstTuple("node_size", None)
    NODE_RANK = ConstTuple("node_rank", None)
    NGPUS_PER_NODE = ConstTuple("ngpus_per_node", None)

    SLURM_JOBID = ConstTuple("SLURM_JOBID", None)
    SLURM_NODEID = ConstTuple("SLURM_NODEID", None)
    SLURM_PROCID = ConstTuple("SLURM_PROCID", None)
    SLURM_NPROCS = ConstTuple("SLURM_NPROCS", None)
    SLURM_NNODES = ConstTuple("SLURM_NNODES", None)
    SLURM_JOB_GPUS = ConstTuple("SLURM_JOB_GPUS", None)
    SLURM_NODELIST = ConstTuple("SLURM_NODELIST", None)
    GPU_DEVICE_ORDINAL = ConstTuple("GPU_DEVICE_ORDINAL", None)

    OVERSOLD = ConstTuple("oversold", 1)

class EnvironBase:


    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        set_required_params(self, kwargs, EnvironBase._REQUIRED_PARAMS)
        self.gpus = None
        self.node_rank = None
        self.node_size = None
        self.ngpus_per_node = None
        self.world_size = None
        self.oversold = kwargs.get(
            EnvironConst.OVERSOLD.name, EnvironConst.OVERSOLD.value)
        self.backend = kwargs.get(
            EnvironConst.BACKEND.name, EnvironConst.BACKEND.value)
        self.init_method = "env://"
        self.device_map = kwargs.get(*EnvironConst.DEVICE_MAP)
        if self.device_map:
            self.device_map = [int(d) for d in self.device_map.split(",")]
        assert self.oversold >= 1, f"oversold must >= 1."

    def get_device(self, local_rank):
        device = local_rank // self.oversold
        if self.device_map is None:
            return device
        else:
            return self.device_map[device]

    def get_world_rank(self, local_rank):
        return self.node_rank * self.ngpus_per_node + local_rank

    def get_visible_device(self, local_rank):
        device = local_rank // self.oversold
        return self.gpus[device]

    def get_env_dict(self, local_rank = None):
        world_rank = None if local_rank is None else self.get_world_rank(local_rank)
        return {
            "gpus": self.gpus,
            "cluster": self.__class__.__name__,
            "node_rank": self.node_rank,
            "node_size": self.node_size,
            "n_gpus_per_node": self.ngpus_per_node,
            "world_size": self.world_size,
            "world_rank": world_rank,
            "local_rank": local_rank,
            "oversold": self.oversold,
            "backend": self.backend,
            "device_map": self.device_map,
            "init_method": self.init_method
        }


class Kubernetes(EnvironBase):

    _REQUIRED_PARAMS = []


    def __init__(self, **kwargs):
        super(Kubernetes, self).__init__(**kwargs)
        set_required_params(self, kwargs, Kubernetes._REQUIRED_PARAMS)
        self.gpus = os.environ.get(
            *EnvironConst.CUDA_VISIBLE_DEVICES).split(",")
        self.ngpus_per_node = int(os.environ[EnvironConst.GPUS.name])
        if self.ngpus_per_node == 0:
            self.ngpus_per_node = int(os.environ[EnvironConst.TASKS.name])
        self.node_rank = int(os.environ[EnvironConst.RANK.name])
        self.node_size = int(os.environ[EnvironConst.WORLD_SIZE.name])
        self.world_size = self.node_size * self.ngpus_per_node


class Slurm(EnvironBase):


    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        super(Slurm, self).__init__(**kwargs)
        set_required_params(self, kwargs, Slurm._REQUIRED_PARAMS)
        self.node_rank = int(os.environ[EnvironConst.SLURM_NODEID.name])
        self.node_size = int(os.environ[EnvironConst.SLURM_NNODES.name])
        self.node_list = os.environ[EnvironConst.SLURM_NODELIST.name]
        self.ngpus_per_node = int(os.environ[EnvironConst.GPUS.name])
        if self.ngpus_per_node == 0:
            self.ngpus_per_node = int(os.environ[EnvironConst.TASKS.name])
            self.gpus = "SELF-ALLOC"
        else:
            self.gpus = os.environ[EnvironConst.GPU_DEVICE_ORDINAL.name].split(',')
        self.world_size = self.node_size * self.ngpus_per_node
        self.jobid = os.environ[EnvironConst.SLURM_JOBID.name]


class Local(EnvironBase):


    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        super(Local, self).__init__(**kwargs)
        set_required_params(self, kwargs, Local._REQUIRED_PARAMS)
        self.node_rank, self.node_size = 0, 1
        self.world_size = int(os.environ[EnvironConst.WORLD_SIZE.name])
        self.ngpus_per_node = int(os.environ[EnvironConst.WORLD_SIZE.name])
        self.gpus = os.getenv('CUDA_VISIBLE_DEVICES', '0').split(',')
        self.backend = 'gloo'

    def get_device(self, local_rank):
        return 'cpu'

