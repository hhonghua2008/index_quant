



from atom.runner.common import *
from atom.tracer.simple_tracer import SimpleTracer
from atom.runner.constants import RunnerConst
from atom.processor.base import ProcessorBase
from atom.utils.common import Argument
from atom.evaluator.base import EvaluatorBase
#from atom.checkpoint.general_checkpoint import GeneralCheckPoint
from atom.checkpoint.stock_checkpoint import StockCheckPoint


class SimpleEvaluator(EvaluatorBase):

    
    def __init__(self, ctx, model, loss_func):
        super(SimpleEvaluator, self).__init__(ctx, model, loss_func)
        self.tracer = SimpleTracer(ctx)
        self.preprocessor = ProcessorBase(ctx)
        if model is None:
            model = create_model(ctx)
            model = distribute(ctx, model)
            ema_model = create_model(ctx)
            ema_model = distribute(ctx, ema_model)
            snapshot = StockCheckPoint(ctx).load(model, ema_model = ema_model)
                
#        self.model = ema_model
        self.model = model

    def _step(self, inputs):
        label = get_labels(self.ctx, inputs.samples)
        pred = self.model(inputs.samples)
        loss = self.loss_func(pred, label)
        return Argument(
            pred = pred.detach().cpu(),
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
                loader = get_dataloader(self.ctx, RunnerConst.PREDICT.value)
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
        return self.tracer.summary(RunnerConst.EVAL_SUMMARY.value)

