



import copy


from atom.tracer.simple_tracer import SimpleTracer
from atom.utils.common import Argument
from atom.runner.constants import RunnerConst
from atom.runner.common import *
from atom.exporter.base import ExporterBase


logger = get_logger()


class StockTracer(SimpleTracer):


    def __init__(self, ctx, is_training = True):
        super(StockTracer, self).__init__(ctx)
        self.freq = get_checkpoint_freq(ctx)
        self.is_training = is_training
        self.prefix = RunnerConst.LOSS_TRAIN.value if is_training else RunnerConst.LOSS_EVAL.value

        main_config = ctx.config.get('main')
        if RunnerConst.EXPORTER.value in main_config:
            exporter_type = main_config[RunnerConst.EXPORTER.value]
        else:
            exporter_type = RunnerConst.RESULT_EXPORTER.value
        self.exporter = get_subclass_by_name(ExporterBase, exporter_type)(ctx)
        self.has_export = False
        self.writer = ctx.writer
        self.num_targets = ctx.config.get(RunnerConst.NUM_TARGETS.value)
        self.is_fret = ctx.config.get(RunnerConst.RUNNER_TYPE.value) == \
            RunnerConst.FRET.value

    def update(self, output):
        self.step += 1
        for key, value in output.items():
            if key not in self.cached_content:
                continue
            self.cached_content[key].append(value)
        self.export(self.step)
        self.loss += output.loss
        if self.is_training and self.freq > 0 and self.step % self.freq == 0:
            summary = copy.deepcopy(self.basic_summary)
            summary[RunnerConst.TOTAL_LOSS.value] = self.inc_loss
            logger.info(
                self.prefix, epoch = self.epoch,
                batch_idx = self.step, **summary)
        tb_prefix = RunnerConst.TRAIN_SUMMARY.value if self.is_training else \
            RunnerConst.EVAL_SUMMARY.value
        self.writer.write(tb_prefix, step_loss = output.loss)

    def get_result(self, num_days = None):
        
        y_pred = torch.cat(self.cached_content['pred'])
        y_true = torch.cat(self.cached_content['target'])
        y_mask = torch.cat(self.cached_content['mask'])
        
        # If num_days is provided, preserve time dimension even in training
        # This allows IR and other time-series metrics to work during training
        if num_days is not None:
            y_pred = y_pred.reshape([num_days, -1])
            y_true = y_true.reshape([num_days, -1])
            y_mask = y_mask.reshape([num_days, -1])
        elif self.is_training:
            # Training without num_days: flatten for compatibility with most metrics
            y_pred = y_pred.flatten()
            y_true = y_true.flatten()
            y_mask = y_mask.flatten()
        else:
            # Eval phase: num_days is required
            assert num_days is not None, "in eval phase num_days is "\
                "required for StockTracer Summary"
            y_pred = y_pred.reshape([num_days, -1])
            y_true = y_true.reshape([num_days, -1])
            y_mask = y_mask.reshape([num_days, -1])
        return Argument({"y_true": y_true, "y_pred": y_pred, "y_mask": y_mask})

    def summary(self, prefix, num_days = None):
        metric_summary = {}
        if not self.has_export:
            results = self.get_result(num_days)
            y_true = results.y_true
            y_pred = results.y_pred
            y_mask = results.y_mask
            if self.is_training and y_mask.numel() != y_true.numel():
                logger.warning(f"y_mask.numel({y_mask.numel()}) miss-match "
                        f"with y_true.numel({y_true.numel()}), y_mask set to be None")
                y_mask = None
            
            # Calculate metrics
            # Note: If training with shuffle=True and num_days is provided,
            # IR calculation may be inaccurate due to shuffled time order
            metric_summary = {
                name:func.calculate(y_pred, y_true, sample_weight = y_mask)
                for name, func in self.metrics.items()}
        metric_summary[RunnerConst.TOTAL_LOSS.value] = self.loss / self.step
        summary = copy.deepcopy(self.basic_summary)
        summary.update(**metric_summary)

        if prefix:
            logger.info(prefix, epoch = self.epoch, **summary)
        self.export(self.step + 1, enforce = True)
        tb_prefix = RunnerConst.TRAIN_SUMMARY.value if self.is_training else \
            RunnerConst.EVAL_SUMMARY.value
        self.writer.write(prefix if prefix else tb_prefix, **metric_summary)
        return summary


