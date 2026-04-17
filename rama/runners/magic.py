import json
import yaml
import dataclasses
import sqlite3
import numpy as np
import pandas as pd
import torch

import rama.utils
import rama.dataloaders
import rama.expressions
import rama.models
import rama.transforms
import rama.suggests
import rama.metrics
import rama.runners

from rama.utils import (
    instantiate,
    snake_to_camel
)

from rama.utils import distributed as dist_utils
#from rama.utils.npy_reader import NpyReader
from rama.utils.tensor_cache import TensorCache
from rama.expressions import Expression

from .base import BaseRunner
from .beamsearch import BeamsearchRunner




class MagicRunner(BeamsearchRunner):
    def load_data(self):
        if getattr(self, "data_loaded", False):
            return
        dist_utils.debug('Loading data ...')
        self.data = instantiate(
            rama.dataloaders.BaseData,
            self.config.data,
            rama.dataloaders.MagicData,
        )
        self.data.load()
        global_dict = {
            "torch": torch,
            "rama": rama,
            "np": np,
            "stats": rama.utils.stats,
            "compute_expr": (lambda expr: Expression.from_str(expr)({**self.data.data_dict, **self.input_dict}))
        }
        self.input_dict = {}
        for name, desc in self.config.features.items():
            self.input_dict[name] = eval(desc, global_dict, {**self.data.data_dict, **self.input_dict}).contiguous()
        self.groups = {}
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
        # 加载多个 target，保持分离（与 BasicRunner 一致，用于对每个 target 分别计算 IC）
        self._target_list = []
        for t_expr in self.config.targets:
            t = eval(t_expr, global_dict, self.data.data_dict).float().contiguous().to(self.config.device)
            t[~self.data.valid] = np.nan
            self._target_list.append(t)
        self.target = sum(w * t for w, t in zip(self.config.target_weights, self._target_list))

        self.input_dict = TensorCache(self.input_dict, capacity=self.config.tensor_capacity)

        self.print_stats("target", self.target)
        self.valid_mask = self.data.valid
        self.feature_valid_mask = self.data.feature_valid
        self.target_mask = torch.isfinite(self.target)
        for t in self._target_list:
            self.target_mask = self.target_mask & torch.isfinite(t)
        self.back_tis = self.data.back_tis
        del self.data.data_dict

        self.subsample_transform = rama.transforms.SampleTransform(shape = self.target_mask.sum(), sample_rate = self.config.subsample)

        periods = list(sorted(set(self.config.periods + [1])))
        n_iis, n_tis = self.target_mask.shape
        timestamps = {p: torch.arange(n_tis // p, device = self.config.device) * p for p in periods}
        broadcast_idx = {}
        for pi in periods:
            for pj in periods:
                shape_pair = (torch.Size([n_iis, n_tis // pi]), torch.Size([n_iis, n_tis // pj]))
                if pi > pj:
                    ti_mapping = torch.arange(n_tis // pi, device = self.config.device) * (pi // pj)
                else:
                    ti_mapping = torch.arange(n_tis // pi, device = self.config.device) // (pj // pi)
                broadcast_idx[shape_pair] = (torch.arange(n_iis, device = self.config.device).unsqueeze(-1) * (n_tis // pj) + ti_mapping.unsqueeze(0)).contiguous()
        self.input_dict["broadcast_idx"] = broadcast_idx

        self.raw_transform = rama.transforms.SequentialTransform(
            [
                lambda input: input.flatten()[broadcast_idx[(self.target_mask.shape, input.shape)]],
                rama.transforms.IndexTransfrom(self.target_mask),
                self.subsample_transform,
            ]
        )

        self.transform = rama.transforms.SequentialTransform(
            [
                lambda input: input.flatten()[broadcast_idx[(self.target_mask.shape, input.shape)]],
                rama.transforms.MaskTransform(self.feature_valid_mask, np.nan),
                rama.transforms.FillnfTransform(np.nan),
                *[
                    instantiate(rama.transforms.Transform, tf)
                    for tf in self.config.transform
                ],
                rama.transforms.IndexTransfrom(self.target_mask),
                self.subsample_transform,
                rama.transforms.FillnfTransform(0.0),
            ]
        )

        if self.config.target_transform is None:
            self.target_transform = self.transform
        else:
            self.target_transform = rama.transforms.SequentialTransform(
                [
                    rama.transforms.MaskTransform(self.valid_mask, np.nan),
                    rama.transforms.FillnfTransform(np.nan),
                    *[
                        instantiate(rama.transforms.Transform, tf)
                        for tf in self.config.target_transform
                    ],
                    rama.transforms.IndexTransfrom(self.target_mask),
                    self.subsample_transform,
                    rama.transforms.FillnfTransform(0.0),
                ]
            )

        self.target_samples_list = [self.target_transform(t) for t in self._target_list]
        self.target_samples = sum(
            w * s for w, s in zip(self.config.target_weights, self.target_samples_list)
        )

        self.data_loaded = True





