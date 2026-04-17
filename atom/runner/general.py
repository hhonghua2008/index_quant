



import numpy as np
from atom.runner.common import *
from atom.exporter import get_model_exporter










from atom.runner.types import Context

from atom.runner.base import RunnerBase
from atom.runner.constants import RunnerConst
from atom.runner.engine import *
from atom.utils.atom_logger import create_logger
from atom.tracer.sync_stock_tracer import SyncStockTracer
from atom.evaluator.sync_stock_evaluator import SyncStockEvaluator

from atom.tracer.base import TracerBase
from atom.processor.base import ProcessorBase
from atom.evaluator.base import EvaluatorBase
from atom.checkpoint.base import CheckPointBase
from atom.trainer.base import TrainerBase
from atom.trainer.stock_trainer import StockTrainer

class GeneralRunner(RunnerBase):


    def __init__(self, local_rank, env, args):
        super(GeneralRunner, self).__init__(local_rank, env, args)
        self.ctx = Context(local_rank, env, args)
        if self.ctx.device != 'cpu':
            torch.cuda.set_device(self.ctx.device)

        self.logger = create_logger(
            level = self.ctx.log_level, file_path = self.ctx.log_file)
        self.logger.info(
            f'{os.getpid()} Initializing process group with: '
            f'runner = {self.ctx.args.runner}, device = {self.ctx.device},'
            f'env = {self.ctx.env.get_env_dict(self.ctx.local_rank)}')




    def train(self, model):


        self.logger.info(f'start create optim, loss_func, trainer ...')
        model = distribute(self.ctx, model)
        optim = create_optim(self.ctx, model)
        loss_func = create_loss_func(self.ctx)

        tracer = create_tracer(self.ctx)

        preprocessor = create_processor(self.ctx, RunnerConst.PREPROCESSOR.value)

        checkpoint = create_checkpoint(self.ctx)
        self.trainer = create_trainer(
            self.ctx, model = model, loss_func = loss_func, optim = optim)
        self.logger.info(f'start train ...')
        return self.trainer()


    def eval(self, model):
        model = create_model(self.ctx)
        model = distribute(self.ctx, model)
        mode = self.ctx.args.mode
        results = None
        dl = get_dataloader(self.ctx, mode)

        loss_func = create_loss_func(self.ctx)
        loss_func.num_stocks = dl.dataset.num_stocks

        evaluator = create_evaluator(self.ctx, model = None, loss_func = loss_func)


        self.logger.info(f'evaluating ...')

        results = evaluator(dl)

        self.logger.info(mode, **results)

        return results














    def run(self, mode):
        model = create_model(self.ctx)
        self.mode = mode
        results = None

        if mode == RunnerConst.TRAIN.value:
            return self.train(model)
        elif mode in [
            RunnerConst.EVAL.value,
            RunnerConst.TEST.value,
            RunnerConst.PREDICT.value]:
            return self.eval(model)
        elif mode == 'export':
            self.ctx.arg.mode = RunnerConst.PREDICT.value
            loss_func = create_loss_func(self.ctx)
            tracer = create_tracer(self.ctx)
            preprocessor = create_processor(self.ctx, RunnerConst.PREPROCESSOR.value)

            evaluator = create_evaluator(self.ctx, model = None, loss_func = loss_func)

            exporter = get_model_exporter(self.ctx)
            exporter.execute(evaluator.model, in_module = True)
        return results

            

