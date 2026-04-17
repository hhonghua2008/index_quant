



import queue
import torch
import torch.nn as nn
import warnings
import numpy as np

from collections import defaultdict
from atom.layers.loss import LossBase
from atom.layers.predict import PredictBase
from atom.layers.baselayer import BaseLayer
from atom.models.embedding import EmbeddingBase

from atom.utils.common import merge
from atom.utils.common import ConstTuple
from atom.utils.common import set_required_params
from atom.utils.common import get_subclass_by_name


class BaseModelConst():

    TASK = ConstTuple("task", None)
    TYPE = ConstTuple("type", None)
    NAME = ConstTuple("name", None)
    INPUT = ConstTuple("input", None)
    DEVICE = ConstTuple("device", None)
    PARALLEL = ConstTuple("parallel", 'ddp')
    LAYER_DEFS = ConstTuple("layer_defs", {})
    ALL_LAYERS = ConstTuple("all_layers", None)
    ALL_FEATURES = ConstTuple("all_features", None)
    FEATURE_DEFS = ConstTuple("feature_defs", None)
    EMBEDDING_TYPE = ConstTuple("embedding_type", "GeneralEmbedding")


class BaseModel(torch.nn.Module):























    _REQUIRED_PARAM = [
        BaseModelConst.NAME,
        BaseModelConst.DEVICE,
        BaseModelConst.ALL_FEATURES,
        BaseModelConst.FEATURE_DEFS,
    ]
    
    def __init__(self, **kwargs):
        super(BaseModel, self).__init__()
        set_required_params(self, kwargs, BaseModel._REQUIRED_PARAM)
        self.parallel = kwargs.get(*BaseModelConst.PARALLEL)
        self.layer_defs = kwargs.get(*BaseModelConst.LAYER_DEFS)
        self.embedding_type = kwargs.get(*BaseModelConst.EMBEDDING_TYPE)
        if type(kwargs['all_features']) is dict:
            self.embedding = nn.ModuleDict()
            self.input_groups = {}
            new_kwargs = dict(kwargs)
            for key in kwargs['all_features']:
                new_kwargs['all_features'] = kwargs['all_features'][key]
                new_kwargs['feature_defs'] = kwargs['feature_defs'][key]
                self.embedding[key] = get_subclass_by_name(
                    EmbeddingBase, self.embedding_type)(**new_kwargs)
                self.input_groups[key] = self.embedding[key].input_groups
        else:
            self.embedding = get_subclass_by_name(
                EmbeddingBase, self.embedding_type)(**kwargs)
            self.input_groups = self.embedding.input_groups

        self.task = kwargs.get(*BaseModelConst.TASK)
        if self.task:
            self.out = get_subclass_by_name(
                PredictBase, self.task[BaseModelConst.TYPE.name])(
                    **self.task)
       
    def _embedding(self, batch):
        if type(batch) is dict:
            result = {}
            for key in batch:
                result[key] = self.embedding[key](batch[key])
            return result
        else:
            return self.embedding(batch)

