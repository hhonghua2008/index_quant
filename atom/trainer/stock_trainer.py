


import time
import math
import copy
import torch.distributed as dist

from contextlib import nullcontext
from atom.trainer.base import TrainerBase
from atom.utils.common import Argument
from atom.utils.common import get_cuda_usage
from atom.runner.common import *
from atom.runner.constants import RunnerConst
from atom.utils.atom_logger import get_logger
from atom.runner.metric import BestMetric
from atom.processor.base import ProcessorBase
from atom.runner.grad import GeneralScaler
from atom.tracer.stock_tracer import StockTracer
from atom.tracer.time_tracer import TimeTracer
from atom.checkpoint.stock_checkpoint import StockCheckPoint
from atom.processor.stock_processor import StockPreProcessor
from atom.processor.fret_processor import FretAfterProcessor
from atom.runner.model import EMAModel
#from atom.evaluator.sync_stock_evaluator import SyncStockEvaluator
from atom.evaluator.stock_evaluator import StockEvaluator



logger = get_logger()


class StockTrainer(TrainerBase):


    def __init__(self, ctx, model, loss_func, optim):
        super(StockTrainer, self).__init__(ctx, model, loss_func, optim)
        self.tracer = StockTracer(ctx)
        self.best_metric = BestMetric(ctx)
        self.time_tracer = TimeTracer(ctx)
        self.checkpoint = StockCheckPoint(ctx)
        self.grad_scaler = GeneralScaler(ctx)
        self.preprocessor = StockPreProcessor(ctx)
        self.afterprocessor = FretAfterProcessor(ctx)
        self.ema_model = self.init_ema_model(ctx, model)
        self.lr_scheduler = self.init_lr_scheduler(ctx, optim)
        self.load_checkpoint()
#        self.evaluator = SyncStockEvaluator(
        self.evaluator = StockEvaluator(
            ctx,
            self.model if self.ema_model.model is None else self.ema_model.model,
            loss_func)
#        self.tester = SyncStockEvaluator(
        self.tester = StockEvaluator(
            ctx,
            self.model if self.ema_model.model is None else self.ema_model.model,
            loss_func)
#        self.aux_loss_func, self.aux_start_weight, self.aux_end_weight = create_aux_loss_func(self.ctx)

        dat_def = get_datadef(ctx, ctx.args.mode)
        self.sync_per_n_batch = dat_def[
            RunnerConst.SYNC_PER_N_BATCH.value]


    def init_ema_model(self, ctx, model):
        return EMAModel(ctx, model)

    def init_lr_scheduler(self, ctx, optim):
        return create_lr_scheduler(ctx, optim)

    def load_checkpoint(self):
        snapshot = self.checkpoint.load(
            self.model,
            optimizer = self.optim, best_metric = self.best_metric,
            ema_model = self.ema_model, lr_scheduler = self.lr_scheduler)

        if 'ema_model' in snapshot:
            self.ema_model.load_state_dict(copy.deepcopy(self.model.state_dict()))
            logger.info(f'loaded ema_model from snapshot')
        else:
            logger.info(f'failed to find ema_model from snapshot, use model')

        self.epoch = snapshot.get('epoch', self.epoch)
        self.break_point_batch_idx = snapshot.get('batch_idx', None)

    def _step(self, inputs, n_shares = 1.0):
        pred = self.model(inputs.samples)
        loss = self.loss_func(pred, inputs.target, inputs.mask)
        (loss / n_shares).backward()
        self.optim.step()
        self.optim.zero_grad()
        return Argument(
            pred = pred.detach().cpu(),
            target = inputs.target.detach().cpu(),
            mask = inputs.mask.detach().cpu(),
            loss = loss.data.item())

    def _calculate(self, inputs, n_shares = 1.0):
        with self.grad_scaler.context():
            inputs.pred = self.model(inputs.samples)
            self.time_tracer.update('forward')
            inputs = self.afterprocessor(inputs)
            self.time_tracer.update('afterprocess')
            loss = self.loss_func(
                inputs.pred, inputs.target, inputs.mask)



            self.time_tracer.update('get-loss')
        self.grad_scaler.scale(loss / n_shares).backward()
        self.time_tracer.update('backeward')
        return Argument(
            pred = inputs.pred.detach().cpu(),
            mask = inputs.mask.detach().cpu(),
            target = inputs.target.detach().cpu(),
            loss = loss.data.item())

    def _update(self):
        self.grad_scaler.step(self.optim)
        self.grad_scaler.update()
        self.optim.zero_grad()
        self.time_tracer.update('step')
        self.ema_model.update(self.model)

    def _traversal(self, loader):
        self.model.train()
        self.tracer.reset(self.epoch)
        self.time_tracer.reset(self.epoch)
        for batch_idx, batch_data in enumerate(loader):
            next_batch_idx = batch_idx + 1
            inputs = Argument(**batch_data)
            self.time_tracer.update('fetch')
            self.preprocessor(inputs)
            self.time_tracer.update('preprocessor')
            inputs.target = inputs.label if hasattr(inputs, "label") else get_labels(self.ctx, inputs.samples)
            self.time_tracer.update('get-label')
            is_need_sync = next_batch_idx % self.sync_per_n_batch == 0 or next_batch_idx == len(loader)
            if math.ceil(next_batch_idx / self.sync_per_n_batch) * self.sync_per_n_batch > len(loader):
                num_iter_in_this_sync = len(loader) % self.sync_per_n_batch
            else:
                num_iter_in_this_sync = self.sync_per_n_batch

            sync_ctx = nullcontext if is_need_sync else self.model.no_sync
            with sync_ctx():
                output = self._calculate(inputs, num_iter_in_this_sync)
            if is_need_sync:
                self._update()
            self.tracer.update(output)
            self.time_tracer.snap(batch_idx)

            self.checkpoint.save(
                self.epoch, next_batch_idx, self.ema_model,
                optimizer = self.optim, best_metric = self.best_metric,
                ema_model = self.ema_model, lr_scheduler = self.lr_scheduler)
            logger.debug(f'finished with batch_idx: {next_batch_idx}')
        self.time_tracer.to_csv()

    def __call__(self, loader = None):
        torch.cuda.empty_cache()
#        logger.debug(f'current cuda usage is {get_cuda_usage()}')
        if loader is None:
            loader = get_dataloader(self.ctx, 'train')
        if loader is None:
            return
        summary = None
        eval_dl = get_dataloader(self.ctx, 'eval')
        test_dl = get_dataloader(self.ctx, 'test')
        while self.epoch < self.ctx.max_epochs:
            self.epoch += 1
            time_t = time.time()
            torch.cuda.empty_cache()
#            logger.debug(f'current cuda usae is {get_cuda_usage()}')
            self._traversal(loader)
#            logger.info(f'training on epoch: {self.epoch} cost: {time.time() - time_t}s')
            # Get num_days from loader if available (for IR and other time-series metrics)
            # Note: Even with shuffle=True, we pass num_days to preserve 2D structure for metrics
            # like PearsonCorrelationAll, which calculates per-day ICs then averages them.
            # The "days" here represent grouping based on reshape, not actual calendar days.
            train_num_days = None
            try:
                if hasattr(loader, 'dataset') and hasattr(loader.dataset, 'num_valid_days'):
                    train_num_days = loader.dataset.num_valid_days
            except Exception as e:
                logger.warning(f"Failed to get num_valid_days from dataset: {e}")
            self.tracer.summary(RunnerConst.TRAIN_SUMMARY.value, num_days=train_num_days)
            summary = self.evaluator(eval_dl, self.epoch)
            self.best_metric.update(summary)



            self.checkpoint.save(
                self.epoch, -len(loader), self.model,
                optimizer = self.optim, best_metric = self.best_metric,
                ema_model = self.ema_model, lr_scheduler = self.lr_scheduler)
#            logger.info(f'save checkpoint.')
            if self.best_metric.value is not None:
                summary[RunnerConst.BEST_METRIC.value] = self.best_metric.value
            logger.info(RunnerConst.EVAL_SUMMARY.value, epoch = self.epoch, **summary)
            loader.sampler.set_epoch(self.epoch)
            if test_dl is not None:
                self.tester(test_dl, self.epoch, prefix = RunnerConst.TEST_SUMMARY.value)
            dist.barrier()
        logger.info(f'training finished')
        return summary

