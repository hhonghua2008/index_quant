



import torch.distributed as dist


from atom.trainer.base import TrainerBase
from atom.utils.common import Argument
from atom.runner.common import *
from atom.runner.constants import RunnerConst
from atom.utils.atom_logger import get_logger
from atom.tracer.simple_tracer import SimpleTracer
from atom.runner.metric import BestMetric
from atom.evaluator.simple_evaluator import SimpleEvaluator
from atom.checkpoint.stock_checkpoint import StockCheckPoint
from atom.processor.base import ProcessorBase


logger = get_logger()


class SimpleTrainer(TrainerBase):


    def __init__(self, ctx, model, loss_func, optim):
        super(SimpleTrainer, self).__init__(ctx, model, loss_func, optim)
        self.tracer = SimpleTracer(ctx)
        self.best_metric = BestMetric(ctx)
        self.evaluator = SimpleEvaluator(ctx, model, loss_func)
        self.preprocessor = ProcessorBase(ctx)
        self.checkpoint = StockCheckPoint(ctx)

    def _step(self, inputs):
        label = inputs.label if hasattr(inputs, "label") else get_labels(self.ctx, inputs.samples)
        pred = self.model(inputs.samples)
#        logger.info(f'label shape ={label.shape}, pred shape = {pred.shape}, inputs shape = {inputs.samples.shape}')
#        loss = self.loss_func(pred.reshape(label.shape), label, inputs.mask)
        loss = self.loss_func(pred, label, inputs.mask)
        loss.backward()
        self.optim.step()
        self.optim.zero_grad()
        return Argument(
            pred = pred.detach().cpu(),
            target = label.detach().cpu(),
            mask = inputs.mask.detach().cpu(),
            loss = loss.data.item())

    def _traversal(self, loader):
        self.tracer.reset(self.epoch)
        self.model.train()
        for batch_idx, batch_data in enumerate(loader):
            inputs = Argument(**batch_data)
#            logger.info(f'inputs shape = {inputs.samples.shape}')
            self.preprocessor(inputs)
            output = self._step(inputs)
            self.tracer.update(output)
        return self.tracer.summary(RunnerConst.TRAIN_SUMMARY.value)

    def __call__(self, loader = None):
        if loader is None:
            loader = get_dataloader(self.ctx, 'train')
        if loader is None:
            return
        eval_dl = get_dataloader(self.ctx, 'eval')
        while self.epoch < self.ctx.max_epochs:
            self._traversal(loader)
            summary = self.evaluator(eval_dl, self.epoch)
            self.best_metric.update(summary)
            if self.best_metric.value is not None:
                summary[RunnerConst.BEST_METRIC.value] = self.best_metric.value
            logger.info(RunnerConst.EVAL_SUMMARY.value, epoch = self.epoch, **summary)
            self.epoch += 1
            loader.sampler.set_epoch(self.epoch)
            self.checkpoint.save(self.epoch, -len(loader), self.model, best_metric = self.best_metric)

        dist.barrier()
        logger.info("training finished!!!")
