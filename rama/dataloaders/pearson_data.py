import os, sys
import pandas as pd
import numpy as np
import dataclasses
from dataclasses import dataclass, field, asdict
from typing import List, Dict
import argparse
import yaml
import torch
from rama.utils.common import get_subclass_by_name, get_tradedays, get_device
from rama.utils import distributed as dist_utils
from .base import BaseData

from datetime import datetime, timedelta
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
sys.path.insert(0, ".")

from .base import BaseData

class PearsonData(BaseData):
    @dataclasses.dataclass
    class Config:
        upath: str
        valid: str
        utype: str = 'DailyUniv'  # Default to DailyUniv for backward compatibility
        valid_type: str = 'mask'
        start_date: int = None
        end_date: int = None
        backdays: int = 0
#        device: str = 'cuda'
        device: str = 'cpu'
        base_data: Dict[str, str] = field(default_factory = dict)
        get_data: Dict[str, str] = field(default_factory = dict)
        transpose: bool = True
        tradedays_path: str = None

    def __init__(self, **config):

        filtered_config = self.filter_params(self.Config, config)
        self.config = self.Config(**filtered_config)
        # 只有在显式指定 'auto' 或 'mps' 时才自动检测设备，否则使用默认的 CPU
        if self.config.device in ['auto', 'mps']:
            self.config.device = get_device(self.config.device, verbose=False)
        elif self.config.device != 'cpu':
            # 如果指定了其他设备（如 'cuda'），也进行检测
            self.config.device = get_device(self.config.device, verbose=False)
        # 否则使用默认的 CPU，不需要修改

    
    def filter_params(self, data_class, data):
        fields = data_class.__dataclass_fields__.keys()
        return {k:v for k, v in data.items() if k in fields}
    

    def load_data(self, name, data):
        if data.ndim >= 3:
            assert (
                    data.shape[-len(self.univ.shape) :] == self.univ.shape
                    ), f'Expected data {name} to have shape (*, {", ".join([str(i) for i in self.univ.shape])}), got {data.shape} instead!'
            data = data.reshape(
                    *data.shape[: -len(self.univ.shape)],
                    self.univ.total_timesteps,
                    self.univ.n_insts,
                    )
        if self.config.transpose and data.ndim >= 2:
            data = np.ascontiguousarray(np.swapaxes(data, -1, -2))
        if not any(
                [np.issubdtype(data.dtype, dtype) for dtype in [np.number, np.bool_]]
                ):
            data = np.unique(data, return_inverse = True)[1].reshape(data.shape)
        if np.issubdtype(data.dtype, np.floating):
            data = data.astype(np.float32)
        return torch.tensor(data, device = self.config.device)


    def load(self, mask_back_tis = True):
        dist_utils.debug(f'start_date = {self.config.start_date}, end_date = {self.config.end_date}, backdays = {self.config.backdays}')
        # Dynamically import and create the Univ class based on utype
        try:
            meta_module = __import__('pearson.meta.meta', fromlist=[self.config.utype])
            univ_class = getattr(meta_module, self.config.utype)
        except AttributeError:
            raise ValueError(f"Univ type '{self.config.utype}' not found in pearson.meta.meta. Available types: BasicUniv, DailyUniv, SimpleDailyUniv")
        self.univ = univ_class(self.config.upath, start_date = self.config.start_date, end_date = self.config.end_date, backdays = self.config.backdays)
        dates = self.univ.dates
        dist_utils.debug(f'univ_start_date = {dates[0]}, dates num = {len(dates)}')
        worker_len = (len(dates) - 1) // dist_utils.get_world_size() + 1
        self.start_date = dates[worker_len * dist_utils.get_rank()]
        self.end_date = dates[min(worker_len * (dist_utils.get_rank() + 1), len(dates)) - 1]
        dist_utils.debug(f'Worker date range: [{self.start_date}, {self.end_date}]')

        self.data_dict = {}
        for name, path in self.config.base_data.items():
            data = self.univ.load(path)
            self.data_dict[name] = self.load_data(name, data)
            self.shape = data.shape

        for name, options in self.config.get_data.items():
            func_name = "get_" + options["type"]
            data = getattr(self.univ, func_name)(**options["kwargs"])
            if isinstance(data, dict):
                for subname in data:
                    self.data_dict[f"{name}-{subname}"] = self.load_data(f"{name}_{subname}", data[subname])
            else:
                self.data_dict[name] = self.load_data(name, data)
        
        self.valid = self.load_data("valid", getattr(self.univ, "get_" + self.config.valid_type)(self.config.valid))
        dist_utils.debug(f'valid shape = {self.valid.shape}')
        if len(self.univ.shape) == 3:
            self.back_tis = self.univ.shape[1] * self.config.backdays
        else:
            self.back_tis = self.config.backdays

        if mask_back_tis:
            if self.config.transpose:
                self.valid[..., :self.back_tis] = False
            else:
                self.valid[: self.back_tis, ...] = False
        
#        self.valid = torch.ones_like(self.valid)
        return self


        

def cmd_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type = str, required = True)
    parser.add_argument('-l', '--log', type = str, required = False)
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = cmd_parser()
    with open(args.config) as f:
        import yaml
        config = yaml.load(f, Loader = yaml.FullLoader)
        ins = PearsonData(**config)
#        ins.process()
