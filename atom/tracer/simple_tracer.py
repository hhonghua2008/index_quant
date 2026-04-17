


import copy
from atom.tracer.base import TracerBase
from atom.utils.common import Argument
from atom.exporter.result_exporter import ResultExporter
from atom.runner.constants import RunnerConst
from atom.runner.common import *
from atom.metrics.core import MetricBase


logger = get_logger()


class SimpleTracer(TracerBase):






    def __init__(self, ctx):
        super(SimpleTracer, self).__init__(ctx)
        self.phase = ctx.args.mode
        self.metrics = ctx.config.get(
            RunnerConst.METRICS.value)
        for n, v in self.metrics.items():

            _type = v.get(RunnerConst.TYPE.value, n)
            self.metrics[n] = get_subclass_by_name(
                MetricBase, _type)(**v)
        self.freq = get_checkpoint_freq(ctx)
        logger.info(f'freq = {self.freq}')
        self.basic_summary = get_basic_summary(ctx)
        self.exporter = ResultExporter(ctx)
        self.has_export = False
        self.cached_content = {}
        for name in ['pred', 'target', 'mask']:
            self.cached_content[name] = []
        for name in self.exporter.export_extra_content:
            self.cached_content[name] = []

    def reset(self, epoch):
        for key in self.cached_content:
            self.cached_content[key] = []
        self.loss = 0
        self.step = 0
        self.epoch = epoch
        self.step_snap = 0
        self.loss_snap = 0

    def export(self, step, enforce = False):
        if self.exporter(Argument(
            **self.cached_content),
            step, enforce = enforce):
            

            for key in self.cached_content:
                self.cached_content[key] = []
            self.has_export = True


    def update(self, output):
        self.step += 1
        for key, value in output.items():
            if key not in self.cached_content:
                continue
            if key in ['pred', 'target', 'mask']:
                self.cached_content[key].append(value)
            else:
                self.cached_content[key] = [torch.ones(0)]
        self.export(self.step)
        self.loss += output.loss
        if self.freq > 0 and self.step % self.freq == 0:
            summary = copy.deepcopy(self.basic_summary)
            summary[RunnerConst.TOTAL_LOSS.value] = self.inc_loss
            logger.info(
                "SUMMARY", phase = self.phase,
                epch = self.epoch, batch_idx = self.step, **summary)

    @property
    def inc_loss(self):

        inc_loss = self.loss - self.loss_snap
        inc_step = self.step - self.step_snap
        self.loss_snap = self.loss
        self.step_snap = self.step
        return inc_loss / inc_step

    def summary(self, prefix = None):
        summary = copy.deepcopy(self.basic_summary)
        summary[RunnerConst.TOTAL_LOSS.value] = self.loss / self.step
        if not self.has_export:
            y_pred = torch.cat(self.cached_content['pred']).flatten()
            y_true = torch.cat(self.cached_content['target']).flatten()
            y_mask = torch.cat(self.cached_content['mask']).flatten()
            summary[RunnerConst.TOTAL_LOSS.value] = self.loss / self.step
            summary.update(**{
                name:func.calculate(y_pred, y_true, sample_weight = y_mask)
                for name, func in self.metrics.items()})
        if prefix:
            logger.info(prefix, epoch = self.epoch, **summary)
        self.export(self.step + 1, enforce = True)
        return summary
