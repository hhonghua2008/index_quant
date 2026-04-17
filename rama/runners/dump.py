import json
import yaml
import dataclasses
import numpy as np
import pandas as pd
import torch
import logging
import os
import sys

import rama.utils
import rama.dataloaders
import rama.expressions
import rama.models
import rama.transforms
import rama.suggests
import rama.metrics
import rama.runners
from rama import transforms
from rama import dataloaders

from rama.utils import (
    get_all_subclasses,
    get_subclass_by_name,
    instantiate,
    snake_to_camel,
    get_device
)

from rama.utils.tensor_cache import TensorCache
from rama.expressions import Expression
from .basic import BasicRunner, AlphaSqliteClient

# 导入 rama 的元数据模块
try:
    from rama.utils.metadata import create_metadata_from_rama_dump, save_metadata
    METADATA_AVAILABLE = True
except ImportError:
    METADATA_AVAILABLE = False
    logging.warning("rama.utils.metadata not available, metadata.json will not be saved")

class DumpRunner(BasicRunner):
    @dataclasses.dataclass
    class Config:
        data: dict
        features: dict = dataclasses.field(default_factory = dict)
        groups: dict = dataclasses.field(default_factory = dict)
        expressions: list = dataclasses.field(default_factory = list)
        delay: int = 0
        path: str = None
        transform: dict = dataclasses.field(default_factory = dict)
        fast: bool = False
        tradedays_path: str = None
        device: str = 'cpu'
        periods: list = dataclasses.field(default_factory = list)
        data_type: str = 'label'
        sql: dict = None  # Optional SQL database configuration
        max_alphas: int = None  # Optional max_alphas for reading from database
    
        @staticmethod
        def list_to_dict(x):
            if isinstance(x, list):
                return {i: i for i in x}
            else:
                return x

        @staticmethod
        def dict_to_list_of_dicts(x):
            if isinstance(x, dict):
                return [
                    dict(type = snake_to_camel(key) + 'Transform', kwargs = value)
                    for key, value in x.items()
                ]
            else:
                return x

        def __post_init__(self):
            self.features = self.list_to_dict(self.features)
            self.groups = self.list_to_dict(self.groups)
            self.transform = self.dict_to_list_of_dicts(self.transform)
            # 只有在显式指定 'auto' 或 'mps' 时才自动检测设备，否则使用默认的 CPU
            if self.device in ['auto', 'mps']:
                self.device = get_device(self.device, verbose=True)
            else:
                # 默认使用 CPU，不输出日志（保持安静）
                if self.device != 'cpu':
                    # 如果指定了其他设备（如 'cuda'），也进行检测
                    self.device = get_device(self.device, verbose=True)
                else:
                    # 默认 CPU，静默使用
                    pass

    def __init__(self, config):
        if isinstance(config, str):
            config = yaml.load(open(config, 'r'), Loader = yaml.FullLoader)
        self.config = self.Config(**config)
        
        # Initialize SQL only when expressions is empty and we need to read from db
        self.sql = None
        if self.config.sql is not None and not self.config.expressions:
            self.sql = AlphaSqliteClient(**self.config.sql)
        
        self.data = instantiate(
            rama.dataloaders.PearsonData,
            {
                **self.config.data,
                "valid_type": 'valid',
            }
        ).load()
        global_dict = {
            "torch": torch,
            "rama": rama,
            "np": np,
            "stats": rama.utils.stats,
        }

        self.input_dict = {}
        for name, desc in self.config.features.items():
            self.input_dict[name] = eval(desc, global_dict, {**self.data.data_dict, **self.input_dict}).contiguous()
        for name, desc in self.config.groups.items():
            self.input_dict[name] = (
                eval(desc, global_dict, {**self.data.data_dict, **self.input_dict})
                .long()
                .contiguous()
                .cpu()
            )
        for name in self.config.features:
            self.input_dict[name] = rama.utils.shift(self.input_dict[name], self.config.delay)
        for name in self.config.groups:
            self.input_dict[name] = rama.utils.shift(self.input_dict[name], self.config.delay, fill = 0)

        self.valid_mask = self.data.valid[..., self.data.back_tis:]

        broadcast_idx = {}
        shapes = set(self.input_dict[name].shape for name in self.config.features)
        for src in shapes:
            for dst in shapes:
                ti_mapping = torch.arange(dst[1], device = self.config.device) * src[1] // dst[1]
                broadcast_idx[(dst, src)] = (torch.arange(dst[0], device = self.config.device).unsqueeze(-1) * src[1] + ti_mapping.unsqueeze(0)).contiguous()

        self.input_dict["broadcast_idx"] = broadcast_idx
        self.input_dict = TensorCache(self.input_dict, capacity = 10, device = self.config.device)
        self.shape = self.valid_mask.shape
       
        self.valid = torch.ones_like(self.data.valid)
        if self.config.data_type == 'label':
            self.valid = self.data.valid
        else:
            self.valid[...,1:] = self.data.valid[...,:-1]


        self.transform = rama.transforms.SequentialTransform(
            [
                lambda input: input.flatten()[broadcast_idx[(self.data.valid.shape, input.shape)]],
#                rama.transforms.MaskTransform(self.data.valid, np.nan),
                rama.transforms.MaskTransform(self.valid, np.nan),
                rama.transforms.FillnfTransform(np.nan),
                *[
                    instantiate(rama.transforms.Transform, tf)
                    for tf in self.config.transform
                ],
                rama.transforms.FillnfTransform(0.0),
            ]
        )
        del self.data.data_dict

    def run(self):
        if self.config.fast:
            logging.info('Running in fast mode.')
        
        # If expressions is empty, try to read from database
        expressions = self.config.expressions
        if not expressions and self.sql is not None:
            logging.info('Expressions list is empty, reading from database...')
            alphas = self.sql.get_alphas(self.config.max_alphas)
            expressions = list(alphas.keys())
            logging.info(f'Loaded {len(expressions)} expressions from database')
        elif not expressions:
            raise ValueError('Expressions list is empty and no SQL database configuration provided')
        
        data = torch.empty(
            (*self.valid_mask.T.shape, len(expressions)),
            dtype = torch.float32,
            device = self.config.device
        )
        logging.info(f'Data shape: {data.shape}, valid shape: {self.valid_mask.shape}, expressions count: {len(expressions)}')
        for i, expr_str in enumerate(expressions):
            logging.debug(f'Computing {i}th expression: {expr_str}')
            expr = Expression.from_str(expr_str)
            expr_data = self.transform(expr(self.input_dict))[..., self.data.back_tis:]
            data[..., i] = expr_data.T
        if self.config.path is not None:
            path = self.config.path
            logging.info(f'Saving to {path}')
            directory = os.path.dirname(path)
            if not os.path.exists(directory):
                os.makedirs(directory)
            np.save(path, data)

            dirname = os.path.dirname(path) 
            np.save(os.path.join(dirname, 'valid.npy'), self.valid_mask.T)
            
            # 保存元数据文件（如果 metadata 模块可用）
            if METADATA_AVAILABLE:
                try:
                    # 获取 rama 配置（从 self.config.data 中提取）
                    rama_config = {
                        'data': {
                            'start_date': self.config.data.get('start_date'),
                            'end_date': self.config.data.get('end_date'),
                            'upath': self.config.data.get('upath'),
                            'backdays': self.config.data.get('backdays', 0),
                        }
                    }
                    
                    # 如果配置中没有日期，尝试从 self.data 获取（向后兼容）
                    if not rama_config['data']['start_date'] and hasattr(self.data, 'univ'):
                        try:
                            trading_days = self.data.univ.tradingdays.days
                            if len(trading_days) > 0:
                                rama_config['data']['start_date'] = int(trading_days[0])
                                rama_config['data']['end_date'] = int(trading_days[-1])
                        except Exception:
                            pass
                    
                    # 确保有必要的配置信息
                    if rama_config['data']['upath'] and rama_config['data']['start_date']:
                        metadata = create_metadata_from_rama_dump(
                            data_path=path,
                            rama_config=rama_config,
                            data_shape=data.shape,
                            valid_shape=self.valid_mask.T.shape if hasattr(self, 'valid_mask') else None,
                            expressions=expressions
                        )
                        
                        metadata_path = os.path.join(dirname, 'metadata.json')
                        save_metadata(metadata, metadata_path)
                        logging.info(f'Saved metadata to {metadata_path}')
                    else:
                        logging.warning(f'Cannot save metadata: missing upath or date range in config')
                except Exception as e:
                    logging.warning(f'Failed to save metadata: {e}')
        else:
            return data




