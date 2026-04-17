

from atom.runner.common import *
from atom.utils.atom_logger import get_logger
from atom.runner.model import EMAModel
from atom.evaluator.mini_evaluator import MiniEvaluator
from atom.checkpoint.stock_checkpoint import StockCheckPoint
from atom.processor.fret_processor import FretAfterProcessor


logger = get_logger()

class StockEvaluator(MiniEvaluator):
    def __init__(self, ctx, model, loss_func):
        super(StockEvaluator, self).__init__(ctx, model, loss_func)
        self.afterprocessor = FretAfterProcessor(ctx)
        self.model = self.get_model(ctx, model)

    def get_model(self, ctx, model):
        mode = ctx.args.mode
        logger.info(f'get model with mode = {mode}')
        if model is None or mode == 'predict':
            model = create_model(ctx)
            model = distribute(ctx, model)
            ema_model = EMAModel(ctx, model)
            checkpoint = StockCheckPoint(ctx)
            snapshot = checkpoint.load(model, ema_model = ema_model)


            if ema_model.model is None:
                return model

            if 'ema_model' in snapshot:
                return model
            else:
                return ema_model.model
        else:
            return model
