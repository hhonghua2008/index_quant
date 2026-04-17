



import copy


from atom.tracer.stock_tracer import StockTracer
from atom.utils.common import Argument
from atom.runner.constants import RunnerConst
from atom.runner.common import *


logger = get_logger()


class SyncStockTracer(StockTracer):
    def __init__(self, ctx, is_training = True):
        assert not is_training, "synchronized stock tracer must not be used in training"
        super(SyncStockTracer, self).__init__(ctx, is_training)
        self.device = ctx.device

        self.rank = None
        self.num_of_all_samples = None
        self.num_of_samples = None
        self.start_sample_idx = None
        self.end_sample_idx = None
        self.group_size = 1

    def update(self, output):
        if self.num_of_all_samples is None:
            self.rank = output.loader.sampler.rank
            self.num_of_all_samples = len(output.loader.dataset)
            self.num_of_samples = output.loader.sampler.num_samples
            self.start_sample_idx, self.end_sample_idx = output.loader.sampler.get_sample_idx_range()
            assert self.start_sample_idx is not None
            assert self.end_sample_idx is not None
            if hasattr(output.loader.sampler, "group_size"):
                self.group_size = output.loader.sampler.group_size
        assert self.rank == output.loader.sampler.rank
        assert self.num_of_all_samples == len(output.loader.dataset)
        assert self.num_of_samples == output.loader.sampler.num_samples
        assert (self.start_sample_idx, self.end_sample_idx) == output.loader.sampler.get_sample_idx_range()
        if hasattr(output.loader.sampler, "group_size"):
            assert self.group_size == output.loader.sampler.group_size
        super().update(output)

    def reset(self, epoch):
        self.num_of_all_samples = None
        super().reset(epoch)

    def valid_pooling(self, feature, out_nodes):
        feat_sum = torch.sum(feature, dim = 0)
        valid_v = torch.where(
            feat_sum != 0,
            torch.full_like(feat_sum, 1),
            torch.full_like(feat_sum, 0))
        transformed_feature = valid_v.repeat(out_nodes, 1)
        return transformed_feature

    def get_result(self, num_days):
        y_pred = torch.cat(self.cached_content['pred'])
        y_true = torch.cat(self.cached_content['target'])
        y_mask = torch.cat(self.cached_content['mask'])
        return self.all_reduce(y_pred, y_true, y_mask, num_days)

    def all_reduce(self, y_pred, y_true, y_mask, num_days):

        num_of_all_samples = self.num_of_all_samples
        size_of_each_sample = int(len(y_true) / self.num_of_samples)
        logger.debug("sample on this shard", num_samples = self.num_of_samples, size_of_each_sample = size_of_each_sample, size_of_dataset = num_of_all_samples)

        start_idx = self.start_sample_idx * size_of_each_sample
        end_idx = self.end_sample_idx * size_of_each_sample

        def all_reduce_data(this_data):
            global_data = torch.zeros(
                (self.group_size, num_of_all_samples * size_of_each_sample, *this_data.shape[1:]),
                device = self.device
            )
            # Fix: copy data to global_data instead of just calling .cpu()
            global_data[self.rank % self.group_size, start_idx:end_idx] = this_data.cpu()
            torch.distributed.all_reduce(global_data)
            global_data = global_data[self.rank % self.group_size].cpu()
            return global_data
        y_pred = all_reduce_data(y_pred)
        y_true = all_reduce_data(y_true)
        y_mask = all_reduce_data(y_mask)

        if self.num_targets > 1:
            y_pred = y_pred.reshape([num_days, -1, self.num_targets]).transpose(2,1)
            y_true = y_true.reshape([num_days, -1, self.num_targets]).transpose(2,1)
        else:
            y_pred = y_pred.reshape([num_days, -1])
            y_true = y_true.reshape([num_days, -1])
        y_mask = y_mask.reshape([num_days, -1])
        if self.is_fret:
            y_pred = y_pred.transpose(-1, 0)
            y_true = y_true.transpose(-1, 0)
            y_mask = y_mask.transpose(-1, 0)
        return Argument({"y_true": y_true, "y_pred": y_pred, "y_mask": y_mask})



