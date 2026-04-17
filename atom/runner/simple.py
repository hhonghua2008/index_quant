



from atom.runner.common import *
from atom.runner.types import Context
from atom.runner.base import RunnerBase
from atom.runner.constants import RunnerConst
from atom.evaluator.simple_evaluator import SimpleEvaluator
from atom.evaluator.stock_evaluator import StockEvaluator
from atom.trainer.simple_trainer import SimpleTrainer
from atom.trainer.stock_trainer import StockTrainer
from atom.exporter import get_model_exporter
from atom.utils.atom_logger import create_logger
from atom.runner.engine import create_trainer, create_evaluator
from atom.trainer.base import TrainerBase
from atom.evaluator.base import EvaluatorBase
from atom.utils.common import get_subclass_by_name


class SimpleRunner(RunnerBase):



    def __init__(self, local_rank, env, args):
        super(SimpleRunner, self).__init__(local_rank, env, args)
        self.ctx = Context(local_rank, env, args)
        if self.ctx.device != 'cpu':
            torch.cuda.set_device(self.ctx.device)

        self.logger = create_logger(
            level = self.ctx.log_level, file_path = self.ctx.log_file)
        self.logger.info(
            f"[{os.getpid()}] Initializing process group with: "
            f"runner = {self.ctx.args.runner}, device = {self.ctx.device}, "
            f"env = {self.ctx.env.get_env_dict(self.ctx.local_rank)}")

    def run(self, mode):
        if mode == 'train':
            self.logger.info(f'start {mode} ...')
            # model
            model = create_model(self.ctx)
            self.logger.info(f'{model}')

            model = distribute(self.ctx, model)
            
            optim = create_optim(self.ctx, model)

            loss_func = create_loss_func(self.ctx)

            # Try to get trainer from config, fallback to SimpleTrainer
            trainer = None
            try:
                trainer_key = "{}.{}".format(RunnerConst.RUNNER.value, RunnerConst.TRAINER.value)
                trainer_def = self.ctx.config.get(trainer_key)
                if trainer_def:
                    trainer = get_subclass_by_name(TrainerBase, trainer_def)(
                        self.ctx, model, loss_func, optim)
                    self.logger.info(f"Using trainer from config: {trainer_def}")
            except Exception as e:
                self.logger.warning(f"Failed to create trainer from config, using SimpleTrainer: {e}")
            
            if trainer is None:
                trainer = SimpleTrainer(self.ctx, model, loss_func, optim)
                self.logger.info("Using default SimpleTrainer")
            
            trainer()
        elif mode in ['eval', 'predict']:
            self.logger.info(f'start {mode} ...')
            # Pass None to let evaluator create and load model from checkpoint
            # This ensures checkpoint is loaded properly in eval/predict mode
            # Try to get evaluator from config, fallback to StockEvaluator
            loss_func = create_loss_func(self.ctx)
            
            evaluator = None
            try:
                evaluator_key = "{}.{}".format(RunnerConst.RUNNER.value, RunnerConst.EVALUATOR.value)
                evaluator_def = self.ctx.config.get(evaluator_key)
                if evaluator_def:
                    evaluator = get_subclass_by_name(EvaluatorBase, evaluator_def)(
                        self.ctx, model=None, loss_func=loss_func)
                    self.logger.info(f"Using evaluator from config: {evaluator_def}")
            except Exception as e:
                self.logger.warning(f"Failed to create evaluator from config, using StockEvaluator: {e}")
            
            if evaluator is None:
                evaluator = StockEvaluator(self.ctx, model=None, loss_func=loss_func)
                self.logger.info("Using default StockEvaluator")
            
            prefix = RunnerConst.EVAL_SUMMARY.value if mode == 'eval' else RunnerConst.PREDICT_SUMMARY.value
            results = evaluator(loader=None, epoch=None)

            self.logger.info(f'{mode}', **results)
            self.logger.info(f'finished {mode} ...')
        elif mode == 'export':
            self.logger.info(f'start {mode} ...')
            self.ctx.args.mode = RunnerConst.PREDICT.value
            evaluator = SimpleEvaluator(self.ctx, None, None)
            exporter = get_model_exporter(self.ctx)
            exporter.execute(evaluator.model)

        
