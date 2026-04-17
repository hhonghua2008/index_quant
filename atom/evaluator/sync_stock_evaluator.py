


import copy
import torch

from atom.runner.common import *
from atom.utils.common import Argument
from atom.utils.atom_logger import get_logger
from atom.evaluator.stock_evaluator import StockEvaluator
from atom.tracer.sync_stock_tracer import SyncStockTracer
from atom.checkpoint.stock_checkpoint import StockCheckPoint


logger = get_logger()


class SyncStockEvaluator(StockEvaluator):
    def __init__(self, ctx, model, loss_func):
        super(SyncStockEvaluator, self).__init__(ctx, model, loss_func)
        self.tracer = SyncStockTracer(ctx, is_training = False)

    def __call__(self, loader = None, epoch = None, prefix = None):
        if loader is None:
            mode = getattr(self.ctx.args, 'mode', RunnerConst.EVAL.value)
            if mode == RunnerConst.PREDICT.value:
                loader = get_dataloader(self.ctx, RunnerConst.PREDICT.value)
            if loader is None:
                loader = get_dataloader(self.ctx, RunnerConst.EVAL.value)
            if loader is None:
                loader = get_dataloader(self.ctx, RunnerConst.PREDICT.value)
        if loader is None:
            logger.info(f'loader is None.')
            return {}
        with torch.no_grad():
            self.model.eval()
            self.tracer.reset(epoch)
            for batch_idx, batch_data in enumerate(loader):
                inputs = Argument(**batch_data)
                self.preprocessor(inputs)
                output = self._step(inputs)
                output.loader = loader
                self.tracer.update(output)
        num_days = loader.dataset.num_valid_days
        return self.tracer.summary(prefix, num_days)

