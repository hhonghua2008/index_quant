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
    snake_to_camel,
    get_device
)

from rama.utils import distributed as dist_utils
from rama.utils.tensor_cache import TensorCache
from rama.expressions import Expression

from .base import BaseRunner


class AlphaSqliteClient:
    def __init__(self, table, options):
        self.table = table
        self.db_options = options
        db = sqlite3.connect(**options)
        cursor = db.cursor()
        sql = (
            f"CREATE TABLE IF NOT EXISTS `{self.table}` ("
            " `alpha` varchar(255) NOT NULL PRIMARY KEY,"
            " `metrics` varchar(255) NOT NULL,"
            " `timestamp` TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
            ")"
        )
        cursor.execute(sql)
        db.commit()

    def add_alphas(self, alphas):
        db = sqlite3.connect(**self.db_options)
        cursor = db.cursor()
        for expr, metrics in alphas.items():
            if isinstance(expr, rama.expressions.Expression):
                alpha = str(expr)
            else:
                alpha = expr
            metrics_json = json.dumps(metrics)
            sql = (
                f"INSERT OR REPLACE INTO {self.table}"
                " (alpha, metrics)"
                f" VALUES ('{alpha}', '{metrics_json}')"
            )
            cursor.execute(sql)
        db.commit()

    def remove_alphas(self, alphas):
        db = sqlite3.connect(**self.db_options)
        cursor = db.cursor()
        for expr in alphas:
            if isinstance(expr, rama.expressions.Expression):
                alpha = str(expr)
            else:
                alpha = expr
            sql = (
                f"DELETE FROM {self.table} WHERE alpha='{alpha}'"
            )
            cursor.execute(sql)
        db.commit()

    def get_alphas(self, max_alphas = None):
        db = sqlite3.connect(**self.db_options)
        cursor = db.cursor()
        sql = f"SELECT alpha, metrics FROM {self.table}"
        cursor.execute(sql)
        alphas = cursor.fetchall()
        alphas = {record[0]: json.loads(record[1]) for record in alphas}
        if max_alphas is not None:
            alphas = {name: value for name, value in alphas.items() if value.get('when', 0) < max_alphas}
        return alphas

    def clear(self):
        db = sqlite3.connect(**self.db_options)
        cursor = db.cursor()
        sql = f"DELETE FROM {self.table}"
        cursor.execute(sql)
        db.commit()


class BasicRunner(BaseRunner):
    @dataclasses.dataclass
    class Config:
        data: dict
        sql: dict
        target: str = None  # 单 target 模式，与 targets 二选一
        targets: list = None  # 多 target 模式，支持多个 target 及权重
        target_weights: list = None  # 各 target 的权重，长度需与 targets 一致，默认等权
        device: str = 'cpu'
        features: dict = dataclasses.field(default_factory = dict)
        groups: dict = dataclasses.field(default_factory = dict)
        delay: int = 0
        subsample: float = 1.0
        transform: list = dataclasses.field(default_factory = list)
        target_transform: list = None
        metric: dict = dataclasses.field(default_factory = dict)
        model: dict = dataclasses.field(default_factory = dict)
        experiment_id: str = None
        store_on_cpu: bool = True
        start_with_alphas: list[str] = dataclasses.field(default_factory = list)
        max_alphas: int = None
        tensor_capacity: int = 1000
        expressions: list = None
        periods: list = dataclasses.field(default_factory = list)
        data_type: str = 'label'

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
            self.target_transform = self.dict_to_list_of_dicts(self.target_transform)
            # 统一 target/targets 为 targets 列表
            if self.targets is not None:
                self.targets = list(self.targets)
                n = len(self.targets)
                if self.target_weights is None:
                    self.target_weights = [1.0 / n] * n
                else:
                    self.target_weights = list(self.target_weights)
                    if len(self.target_weights) != n:
                        raise ValueError(f"target_weights 长度({len(self.target_weights)})需与 targets({n})一致")
                    # 归一化权重
                    total = sum(self.target_weights)
                    self.target_weights = [w / total for w in self.target_weights]
            elif self.target is not None:
                self.targets = [self.target]
                self.target_weights = [1.0]
            else:
                raise ValueError("必须指定 target 或 targets")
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

    def print_stats(self, name, data):
        dist_utils.master_debug(
            "Printing stats for {}:\n{}".format(
                name, pd.Series(data.flatten().tolist()).describe()
            )
        )

    def load_sql(self):
        self.sql = AlphaSqliteClient(**self.config.sql)
        if len(self.sql.get_alphas(self.config.max_alphas)) == 0:
            self.sql.add_alphas({name: {} for name in self.config.start_with_alphas})

    def load_config(self, config):
        self.config = self.Config(**config)

    def __init__(self, config):
        if isinstance(config, str):
            config = yaml.load(open(config, "r"), Loader = yaml.FullLoader)
        self.load_config(config)
        self.load_sql()

    def load_data(self):
        if getattr(self, "data_loaded", False):
            return
        dist_utils.debug('Loading data ...')
        self.data = instantiate(
            rama.dataloaders.BaseData,
            self.config.data,
            rama.dataloaders.PearsonData,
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
        # 加载多个 target，保持分离（用于对每个 target 分别计算 IC 再加权）
        self._target_list = []
        for t_expr in self.config.targets:
            t = eval(t_expr, global_dict, self.data.data_dict).float().contiguous().to(self.config.device)
            t[~self.data.valid] = np.nan
            self._target_list.append(t)
        self.target = sum(w * t for w, t in zip(self.config.target_weights, self._target_list))
        
        from rama.utils.common import check_tensor_device
        check_tensor_device(self.target, "Target")

        self.input_dict = TensorCache(self.input_dict, capacity = self.config.tensor_capacity, device = self.config.device)

        self.print_stats("target", self.target)
        self.target_mask = torch.isfinite(self.target)
        self.valid_mask = self.data.valid
        self.feature_mask = torch.ones_like(self.valid_mask)
        self.feature_mask[...,1:] = self.valid_mask[...,:-1]
        self.back_tis = self.data.back_tis
        del self.data.data_dict

        self.subsample_transform = rama.transforms.SampleTransform(
                shape = self.target_mask.sum(), device = self.config.device, sample_rate = self.config.subsample
        )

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
                rama.transforms.IndexTransform(self.target_mask),
                self.subsample_transform,
            ]
        )

        self.transform = rama.transforms.SequentialTransform(
            [
                lambda input: input.flatten()[broadcast_idx[(self.target_mask.shape, input.shape)]],
#                rama.transforms.MaskTransform(self.valid_mask, np.nan),
                rama.transforms.MaskTransform(self.feature_mask, np.nan),
                rama.transforms.FillnfTransform(np.nan),
                *[
                    instantiate(rama.transforms.Transform, tf)
                    for tf in self.config.transform
                ],
                rama.transforms.IndexTransform(self.target_mask),
#                rama.transforms.FlatTransform(),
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
                    rama.transforms.IndexTransform(self.target_mask),
#                    rama.transforms.FlatTransform(),
                    self.subsample_transform,
                    rama.transforms.FillnfTransform(0.0),
                ]
            )

        self.target_samples_list = [self.target_transform(t) for t in self._target_list]
        self.target_samples = sum(
            w * s for w, s in zip(self.config.target_weights, self.target_samples_list)
        )
        self.data_loaded = True


    def update_alphas(self, new_alphas = None):
        dist_utils.master_debug("Updating alphas ...")
        self.load_data()
        if new_alphas is not None:
            self.sql.add_alphas(new_alphas)
        dist_utils.barrier()
        if dist_utils.is_master():
            new_alphas = self.sql.get_alphas(self.config.max_alphas)
            dist_utils.broadcast_object(new_alphas)
        else:
            new_alphas = dist_utils.broadcast_object(new_alphas)
        if not hasattr(self, "alphas"):
            self.alphas = {}
        if not hasattr(self, "meta"):
            self.meta = torch.empty(
                (0, len(self.target_samples)),
                device = ("cpu" if self.config.store_on_cpu else self.config.device),
            )
        
        for alpha in new_alphas:
            if alpha in self.alphas:
                self.alphas[alpha] = new_alphas[alpha]
        new_alphas = {
            alpha: metrics
            for alpha, metrics in new_alphas.items()
            if alpha not in self.alphas
        }
        if len(new_alphas) == 0:
            return self.alphas
        new_meta = self.meta.new_empty(
            (len(new_alphas) + len(self.alphas), len(self.target_samples))
        )
        new_meta[:len(self.alphas)] = self.meta[:]
        for i, alpha in enumerate(new_alphas):
            expr = Expression.from_str(alpha)
            x = expr(self.input_dict)
            data = self.transform(x)
            new_meta[i + len(self.alphas)] = data
            metric = self.get_metric()
            score = metric(data)
            if hasattr(metric, 'get_per_target_scores'):
                per_target = metric.get_per_target_scores(data)
                ic_str = ", ".join(f"{name}: {ic:.4f}" for name, ic in per_target)
                dist_utils.master_debug(f'add new_alpha: {alpha}, weighted_score: {score:.4f}, per_target: [{ic_str}]')

        self.meta = new_meta
        self.alphas.update(new_alphas)
        return self.alphas


    def get_model(self, target = None, device = 'cuda'):
        if target is None:
            target = self.target_samples
        weights = [metrics.get("weight", 0) for metrics in self.alphas.values()]
        model = rama.models.LinearRegression(
            target.to(device),
            self.meta.to(device).T,
            device = device,
            weights = weights,
            **self.config.model,
        )
        return model

    def store_alpha_weights(self, model):
        weights = model.weights().tolist()
        for name, w in zip(self.alphas, weights):
            self.alphas[name].update({"weight":w})
        self.update_alphas(self.alphas)

    def get_metric(self, target=None):
        """单 target 时 BasicRunner 使用，BeamsearchRunner 会覆盖为支持多 target。"""
        if target is None:
            target = self.target_samples
        if isinstance(target, (list, tuple)):
            target = target[0]
        return instantiate(
            rama.metrics.BaseMetric,
            self.config.metric,
            rama.metrics.ICMetric,
            dict(label=target),
        )

    def get_metrics(self):
        return instantiate(
            rama.metrics.BaseMetric,
            self.config.metric,
            rama.metrics.DistICMetric,
            dict(label=self.target_samples),
        )

    def train(self):
        self.update_alphas()
        model = self.get_model()
        model.train()
        pred = model.predict()
        score = self.get_metrics()(pred)
        dist_utils.master_info(f"Train score: {score}")
        self.store_alpha_weights(model)
        return score

    def eval(self):
        self.update_alphas()
        model = self.get_model()
        pred = model.predict()
        score = self.get_metrics()(pred)
        dist_utils.master_info(f"Eval score: {score}")
        self.store_alpha_weights(model)
        return score

    def predict(self, keep_shape = True, save = True):
        self.update_alphas()
        model = self.get_model()
        pred = model.predict()
        score = self.get_metrics()(pred)
        dist_utils.master_info(f"Predict score: {score}")
        if keep_shape:
            output = torch.full_like(self.target, np.nan)
            output[self.target_mask] = pred
            output = output.T
            output = output[self.data.back_tis:].contiguous()
        else:
            output = pred
        if self.config.experiment_id is not None and save:
            path = f"{self.config.experiment_id}.npy"
            output_shapes = dist_utils.all_gather_object(output.shape)
            if dist_utils.is_master():
                np.lib.format.open_memmap(path, mode = 'w+', dtype = np.float32, shape = (sum(shape[0] for shape in output_shapes), *output_shapes[0][1:]))
            dist_utils.barrier()
            offset = 0
            reader = NpyReader(path)
            for i, shape in enumerate(output_shapes):
                if dist_utils.get_rank() == i:
                    dist_utils.debug(f"Writing {i} segment ...")
                    reader.write(output.cpu().numpy(), offset, offset + shape[0])
                offset += shape[0]
        return output

    def export_dump_config(self):
        if self.config.expressions is not None:
            alphas = self.config.expressions
        else:
            alphas = self.sql.get_alphas(self.config.max_alphas)
            alphas = sorted(alphas.keys(), key = lambda x: (len(x), x))
        transform_config = self.config.transform
        dump_transform_config = []
        for transform in transform_config:
            if transform == 'DistZscoreTransform':
                self.load_data()
                pre_transform = rama.transforms.SequentialTransform(
                    [
                        rama.transforms.MaskTransform(self.valid_mask, np.nan),
                        rama.transforms.FillnfTransform(np.nan),
                        *[
                            instantiate(rama.transforms.Transform, tf)
                            for tf in dump_transform_config
                        ],
                        rama.transforms.IndexTransform(self.valid_mask),
#                        rama.transforms.FlatTransform(),
                        rama.transforms.FillnfTransform(0.1),
                    ]
                )
                mean_list, std_list = [], []
                for i, alpha in enumerate(alphas):
                    x = Expression.from_str(alpha)(self.input_dict)
                    x = pre_transform(x)
                    s, m = rama.utils.stats.diststdmean(x)
                    std_list.append(s.item())
                dump_transform_config.append(dict(
                    type = "FixedZscoreTransform",
                    mean = mean_list,
                    std = std_list
                ))
            else:
                dump_transform_config.append(transform)

        config = rama.runners.DumpRunner.Config(
            data = self.config.data,
            features = self.config.features,
            groups = self.config.groups,
            expressions = alphas,
            delay = self.config.delay,
            periods = self.config.periods,
            transform = dump_transform_config,
        )
        if dist_utils.is_master():
            print(yaml.dump(dataclasses.asdict(config), sort_keys = False))
        return config

    def run(self):
        raise NotImplementedError












