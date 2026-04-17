


import sys
import dgl
import os
import numpy as np
import time
import torch
import yaml
import datatime

from atom.compile.compiler import Config
from atom.utils.common import Argument, get_subclass_by_name, set_required_params
from atom.features.transforms import Compose
from atom.models.basemodel import BaseModel
from atom.runner.common import *
from atom.datasets.sub_dataset import SubDataSetBase
from atom.datasets.dataset import DataSetBase
from atom.runner.utils import Bounder
from atom.runner.constants import RunnerConst
from atom.datasets.utils import DataSetConst
from atom.processor import ProcessorBase
import atom_universe

import logging
from cryptography.fernet import Fernet
import io


global_key = {KEY}


{IMPORT_UTILS}


{IMPORT_APOLLO_BASE}


class PreProcessor:
    def __init__(self, ctx):
        self.atom_preprocessor = get_subclass_by_name(
            ProcessorBase, "StockPreProcessor")(ctx)

    def __call__(self, inputs):
        self.atom_preprocessor(inputs)
        return inputs.samples


class ApolloPythonModel(ApolloBase):


    def __init__(self):
        super().__init__()

    def setup(self, dict_config):
        super().setup(dict_config)
        self.preprocessor = PreProcessor(self.ctx)
        self.num_targets = 1
        if 'num_targets' in ctx.config.get('model.loss_func'):
            self.num_targets = ctx.config.get('model.loss_func.num_targets')
            if self.num_targets > 1:
                self.pred_idx = int(ctx.config.get('main.pred_idx'))


    def infer(self, inputs):
        if self.num_targets > 1:
            if self.pred_idx < 0:
                return torch.mean(self.model(inputs), dim = 1)
            else:
                return self.model(inputs)[:, self.pred_idx]
        else:
            return self.model(inputs)

