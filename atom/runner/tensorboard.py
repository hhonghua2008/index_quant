


import os
import pickle

from torch.utils.tensorboard import SummaryWriter
from atom.utils.common import ConstTuple, ConstValue
from atom.runner.constants import RunnerConst


class TensorBoardConst:
    CHECKPOINT_FILE = ConstValue("checkpoint.pickle")
    STEP = ConstValue("step")


class TensorBoard:

    def __init__(self, ctx):
        self.writer = None
        if not ctx.args.tensorboard or not ctx.is_the_select_device:
            return 
        tensorboard_path = ctx.config.get(RunnerConst.TENSORBOARD_PATH.value)
        if tensorboard_path is None:
            return
        tensorboard_path = os.path.join(tensorboard_path, ctx.model_name)
        self.writer = SummaryWriter(tensorboard_path)

        self.checkpoint = {}
        self.checkpoint_path = os.path.join(tensorboard_path, TensorBoardConst.CHECKPOINT_FILE.value)
        if os.path.exists(self.checkpoint_path):
            with open(self.checkpoint_path, 'rb') as f:
                self.checkpoint = pickle.load(f)
        return

    def write(self, prefix = None, **summary):
        if prefix is None or self.writer is None:
            return
        for m in summary:
            tag = f"{prefix}/{m}"
            step = self.checkpoint.get(tag, 0)
            step += 1
            self.writer.add_scaler(tag, summary[m], step)
            self.checkpoint[tag] = step
        with open(self.checkpoint_path, 'wb') as f:
            pickle.dump(self.checkpoint, f)

