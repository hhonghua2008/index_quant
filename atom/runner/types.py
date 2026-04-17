



import os
import torch

from atom.runner.constants import (
    RunnerConst, DATASET_NAME_MAP)
from atom.runner.tensorboard import TensorBoard
from atom.features.transforms import Compose
from atom.utils.atom_logger import create_logger
from atom.utils.common import get_subclass_by_name
from atom.runner.common import create_feature_compose


class Context:



    def __init__(self, local_rank, env, args):

        self.env = env
        self.args = args
        self.local_rank = local_rank

        self.epoch = 0
        self.steps = 0
        self.best_metric = None
        self.max_epochs = args.config.get(RunnerConst.MAX_EPOCHS.value)

        self.config = args.config

        self.device = env.get_device(self.local_rank)

        self.model_name = args.config.get(RunnerConst.MODEL_NAME.value)




        self.is_the_select_device = \
            self.env.get_world_rank(self.local_rank) == RunnerConst.DEFAULT_WORLD_RANK.value
        
        log_path = args.config.get(RunnerConst.LOG_PATH.value)
        self.output_dir = os.path.normpath(os.path.join(log_path, os.pardir))
        self.log_file = os.path.join(
            log_path,
            f"{RunnerConst.LOG_PREFIX.value}_{self.env.get_world_rank(self.local_rank)}_"
            f"{self.args.experiment_id}.{RunnerConst.LOG_SUFFIX.value}")
        self.log_level = "DEBUG" if args.debug else self.config.get(RunnerConst.LOG_LEVEL.value)
        self.compose = create_feature_compose(self)
        self.writer = TensorBoard(self)

