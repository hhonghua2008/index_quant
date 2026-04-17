



from atom.runner.common import *
from atom.utils.common import Argument
from atom.runner.constants import RunnerConst
from atom.processor.stock_processor import StockPreProcessor
from atom.processor.stock_processor import StockAfterProcessor
from atom.tracer.stock_tracer import StockTracer
from atom.evaluator.base import EvaluatorBase
from atom.utils.atom_logger import get_logger

logger = get_logger()


class MiniEvaluator(EvaluatorBase):


    def __init__(self, ctx, model, loss_func):
        super(MiniEvaluator, self).__init__(ctx, model, loss_func)
        self.tracer = StockTracer(ctx, is_training = False)
        self.preprocessor = StockPreProcessor(ctx)
        self.afterprocessor = StockAfterProcessor(ctx)

    def _step(self, inputs):
        label = inputs.label if hasattr(inputs, "label") else get_labels(self.ctx, inputs.samples)
        inputs.pred = self.model(inputs.samples)
        inputs = self.afterprocessor(inputs)
        loss = self.loss_func(inputs.pred, label, inputs.mask)
        return Argument(
            pred = inputs.pred.detach().cpu(),
            target = label.detach().cpu(),
            mask = inputs.mask.detach().cpu(),
            loss = loss.data.item())

    def __call__(self, loader = None, epoch = None):
        if loader is None:
            mode = getattr(self.ctx.args, 'mode', RunnerConst.EVAL.value)
            if mode == RunnerConst.PREDICT.value:
                loader = get_dataloader(self.ctx, RunnerConst.PREDICT.value)
            if loader is None:
                loader = get_dataloader(self.ctx, RunnerConst.EVAL.value)
        if loader is None:
            return {}
        with torch.no_grad():
            self.model.eval()
            self.tracer.reset(epoch)
            for batch_idx, batch_data in enumerate(loader):
                inputs = Argument(**batch_data)
                self.preprocessor(inputs)
                output = self._step(inputs)
                self.tracer.update(output)
        num_days = loader.dataset.num_valid_days
        return self.tracer.summary(RunnerConst.EVAL_SUMMARY.value, num_days)


