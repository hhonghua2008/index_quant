



import os
import copy

from atom.runner.common import *
from atom.runner.metric import BestMetric
from atom.runner.constants import RunnerConst
from atom.utils.atom_logger import get_logger
from atom.checkpoint.general_checkpoint import GeneralCheckPoint


logger = get_logger()


class StockCheckPoint(GeneralCheckPoint):





    def __init__(self, ctx):
        super(StockCheckPoint, self).__init__(ctx)
        self.best_metric = BestMetric(ctx)
        model_def = ctx.config.get(RunnerConst.MODEL.value)
        self.optim_type = model_def[RunnerConst.OPTIMIZER.value][
            RunnerConst.TYPE.value]
        dat_def = get_datadef(ctx, ctx.args.mode)
        self.checkpoint_path = dat_def.get(
            RunnerConst.MODEL_PATH.value, RunnerConst.CHECKPOINT_DEFAULT.value)

    def new_checkpoint_path(self, epoch, batch_idx, **kw):
        filename_list = super().new_checkpoint_path(epoch, batch_idx, **kw)
        best_metric = kw.get(
            RunnerConst.BEST_METRIC.value, None)
        if best_metric and self.best_metric.value != best_metric.value and best_metric.value is not None:
            logger.info(f"last best_metric({self.best_metric.name}):{self.best_metric.value}, new best_metric({best_metric.name}):{best_metric.value}")
            self.best_metric = copy.deepcopy(best_metric)
            filename = os.path.join(self.checkpoint_dir,
                '{}.best.pth.tar'.format(self.model_name))
            filename_list.append(filename)
        return filename_list

    def build(self, epoch, batch_idx, model, **kw):
        checkpoint = super().build(epoch, batch_idx, model, **kw)

        if RunnerConst.OPTIMIZER.value in checkpoint:
            checkpoint[RunnerConst.OPTIMIZER.value][
                RunnerConst.TYPE.value] = self.optim_type
        return checkpoint

    def load(self, model, **kw):
        snapshot, checkpoint = self.basic_load(
            model, self.checkpoint_path)
        for item in checkpoint:
            logger.info(f'read {item} from checkpoint')
            if item not in kw or kw[item] is None:
                continue
            if item == RunnerConst.OPTIMIZER.value:
                old_type = checkpoint[item][RunnerConst.TYPE.value]
                if old_type != self.optim_type:
                    logger.info(
                        f"optim switch from {old_type} to {self.optim_type}")
                    continue
                else:
                    new_state_dict = kw[item].state_dict()
                    new_state_dict.update({
                        RunnerConst.STATE.value:
                        checkpoint[item][RunnerConst.STATE.value]})
                    kw[item].load_state_dict(new_state_dict)
            else:
                kw[item].load_state_dict(checkpoint[item])
        snapshot.update({k:False for k in kw if k not in checkpoint})
        return snapshot
