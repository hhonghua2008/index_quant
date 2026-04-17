



import math
import torch
import random
import numpy as np
import torch.distributed as dist

from atom.utils.common import ConstTuple
from atom.utils.atom_logger import get_logger
from atom.utils.common import set_required_params
from numpy import array


logger = get_logger()


class SamplerConst():
    SEED = ConstTuple("seed", 0)
    REPLACEMENT = ConstTuple("replacement", False)
    NUM_SAMPLES = ConstTuple("num_samples", None)
    NUM_EPOCHS = ConstTuple("num_epochs", 1)
    GENERATOR = ConstTuple("generator", None)
    REPLACEMENT_BATCH = ConstTuple("replacement_batch", 32)

    GROUP_SIZE = ConstTuple("group_size", 1)
    NUM_REPLICAS = ConstTuple("num_replicas", None)
    RANK = ConstTuple("rank", None)
    SHUFFLE = ConstTuple("shuffle", True)
    DROP_LAST = ConstTuple("drop_last", False)

    BATCH_SIZE = ConstTuple("batch_size", None)

    CHUNK_SIZE = ConstTuple("chunk_size", None)

    NUM_AUG = ConstTuple("num_aug", 0)
    DOWN_SAMPLE = ConstTuple("down_sample", None)

    RECALL_IDS_FILEPATH = ConstTuple("recall_ids_filepath", None)


class _SamplerPlaceHolder(torch.utils.data.sampler.Sampler):



    def __init__(self, data_source, **kwargs):
        pass

    @property
    def num_samples(self):
        raise AttributeError

    def __iter__(self):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class SamplerBase(torch.utils.data.sampler.Sampler):



    def __init__(self, data_source, **kwargs):
        self._sampler = _SamplerPlaceHolder(data_source, **kwargs)

    @property
    def num_samples(self):
        return self._sampler.num_samples

    @property
    def is_batch_sampler(self):
        return False

    def get_replicas(self):
        if hasattr(self._sampler, SamplerConst.NUM_REPLICAS.name):
            return self._sampler.num_replicas
        else:
            return 1

    def __iter__(self):
        return iter(self._sampler)

    def __len__(self):
        return len(self._sampler)


class RandomSampler(SamplerBase):











    def __init__(self, dataset, **kwargs):
        self.shuffle = kwargs.get(*SamplerConst.SHUFFLE)
        if self.shuffle:
            replacement = kwargs.get(
                SamplerConst.REPLACEMENT.name,
                SamplerConst.REPLACEMENT.value)
            num_samples = kwargs.get(
                SamplerConst.NUM_SAMPLES.name,
                SamplerConst.NUM_SAMPLES.value)
            self._sampler = torch.utils.data.sampler.RandomSampler(
                dataset, replacement, num_samples)
        else:
            self._sampler = torch.utils.data.SequentialSampler(dataset)

    def set_epoch(self, epoch):
        pass


class DistributedSampler(SamplerBase):




















    def __init__(self, dataset, **kwargs):
        super(DistributedSampler, self).__init__(dataset, **kwargs)
        param_list = [
            SamplerConst.NUM_REPLICAS, SamplerConst.RANK,
            SamplerConst.SHUFFLE, SamplerConst.SEED]
        

        params = {k.name:kwargs.get(k.name, k.value) for k in param_list}
        self._sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, **params)

    def set_epoch(self, epoch):
        self._sampler.set_epoch(epoch)










class DistributedBatchSampler(SamplerBase):












































    def __init__(self, dataset, **kwargs):
        self._sampler = self.SamplerDef(dataset, **kwargs)

    def set_epoch(self, epoch):
        self._sampler.set_epoch(epoch)

    @property
    def is_batch_sampler(self):
        return True

    @property
    def rank(self):
        return self._sampler.rank

    @property
    def group_size(self):
        return self._sampler.group_size

    def get_sample_idx_range(self):
        return self._sampler.start_sample_idx, self._sampler.end_sample_idx

    class SamplerDef(torch.utils.data.sampler.Sampler):

        _REQUIRED_PARAM = [SamplerConst.BATCH_SIZE]

        def __init__(self, dataset, **kwargs):
            set_required_params(
                self, kwargs, DistributedBatchSampler.SamplerDef._REQUIRED_PARAM)
            num_replicas = kwargs.get(
                SamplerConst.NUM_REPLICAS.name,
                SamplerConst.NUM_REPLICAS.value)
            rank = kwargs.get(
                SamplerConst.RANK.name,
                SamplerConst.RANK.value)
            self.shuffle = kwargs.get(
                SamplerConst.SHUFFLE.name,
                SamplerConst.SHUFFLE.value)
            self.seed = kwargs.get(
                SamplerConst.SEED.name,
                SamplerConst.SEED.value)
            self.chunk_size = kwargs.get(
                SamplerConst.CHUNK_SIZE.name,
                SamplerConst.CHUNK_SIZE.value)
            recall_ids_filepath = kwargs.get(
                SamplerConst.RECALL_IDS_FILEPATH.name,
                SamplerConst.RECALL_IDS_FILEPATH.value)
            self.recall_ids = None
            if recall_ids_filepath is not None:
                try:
                    self.recall_ids = np.load(recall_ids_filepath).tolist()
                except (IOError, ValueError) as error:
                    raise RuntimeError(
                        "load recall ids file error: {}".format(error))
            if num_replicas is None:
                if not dist.is_available():
                    raise RuntimeError(
                        "Requires distributed package to be available")
                num_replicas = dist.get_world_size()
            if rank is None:
                if not dist.is_available():
                    raise RuntimeError(
                        "Requires distributed package to be available")
                rank = dist.get_rank()
            assert num_replicas > 0 and rank >= 0, ("num_replicas must > 0 and "
                    " rank should >= 0")

            if num_replicas == 1 and rank != 0:
                logger.info(f"since num_replicas = {num_replicas}, set origin"
                        f" rank {rank} to 0")
                rank = 0
            self.group_size = kwargs.get(*SamplerConst.GROUP_SIZE)
            self.group_size = min(self.group_size, num_replicas)
            assert num_replicas % self.group_size == 0
            num_replicas = num_replicas // self.group_size
            self.dataset = dataset
            self.indices = list(range(len(self.dataset)))
            if self.recall_ids is not None:
                self.indices = self.recall_ids
            self.original_data_size = len(self.indices)
            self.num_replicas = num_replicas
            self.rank = rank
            self.num_samples = int(
                math.ceil(self.original_data_size * 1.0 / self.num_replicas))
            if self.batch_size <= 0 or self.batch_size > self.num_samples:
                self.batch_size = self.num_samples
            self.total_size = self.num_samples * self.num_replicas
            self.start_sample_idx = None
            self.end_sample_idx = None
            self.set_epoch(0)

        def __iter__(self):
            for idx in range(0, self.num_samples, self.batch_size):
                yield self.indices[idx:idx+self.batch_size]

        def __len__(self):
            return math.ceil(self.num_samples / self.batch_size)

        def set_epoch(self, epoch):








            self.epoch = epoch
            self.start_sample_idx = None
            self.end_sample_idx = None
            if self.shuffle:
                if self.recall_ids is not None:
                    indices = self.recall_ids
                    random.seed(self.seed + self.epoch)
                    random.shuffle(indices)
                else:

                    g = torch.Generator()
                    g.manual_seed(self.seed + self.epoch)
                    indices = torch.randperm(
                        self.original_data_size, generator = g).tolist()
            else:
                if self.recall_ids is not None:
                    indices = self.recall_ids
                else:
                    indices = list(range(self.original_data_size))

            if self.shuffle:
                indices += indices[:(self.total_size - len(indices))]

                assert len(indices) == self.total_size
                group_id = self.rank // self.group_size
                indices = indices[group_id:self.total_size:self.num_replicas]
            else:
                samples_for_node = self.original_data_size // self.num_replicas
                remain_samples = self.original_data_size % self.num_replicas
                group_id = self.rank // self.group_size
                start_idx = group_id * samples_for_node + \
                    min(remain_samples, group_id)
                end_idx = min(start_idx + samples_for_node + 
                        int(remain_samples > group_id), self.original_data_size)
                assert end_idx > start_idx, \
                    f"at least 1 sample exists on this shard: start_idx={start_idx}, " \
                    f"end_idx={end_idx}, samples_for_node = {samples_for_node}, " \
                    f"remain_samples = {remain_samples}, group_id = {group_id}, " \
                    f"original_data_size = {self.original_data_size}"
                indices = indices[start_idx:end_idx]
                self.start_sample_idx = start_idx
                self.end_sample_idx = end_idx
            self.num_samples = len(indices)
            self.indices = indices


class DistributedBatchDownSampler(SamplerBase):

    def __init__(self, dataset, **kwargs):
        self._sampler = self.SamplerDef(dataset, **kwargs)

    def set_epoch(self, epoch):
        self._sampler.set_epoch(epoch)

    @property
    def is_batch_sampler(self):
        return True

    @property
    def rank(self):
        return self._sampler.rank

    @property
    def group_size(self):
        return self._sampler.group_size

    def get_sample_idx_range(self):
        return self._sampler.start_sample_idx, self._sampler.end_sample_idx

    class SamplerDef(torch.utils.data.sampler.Sampler):

        _REQUIRED_PARAM = [SamplerConst.BATCH_SIZE]

        def __init__(self, dataset, **kwargs):
            set_required_params(self, kwargs, DistributedBatchSampler.SamplerDef._REQUIRED_PARAM)
            num_replicas = kwargs.get(
                SamplerConst.NUM_REPLICAS.name,
                SamplerConst.NUM_REPLICAS.value)
            rank = kwargs.get(
                SamplerConst.RANK.name,
                SamplerConst.RANK.value)
            self.shuffle = kwargs.get(
                SamplerConst.SHUFFLE.name,
                SamplerConst.SHUFFLE.value)
            self.seed = kwargs.get(
                SamplerConst.SEED.name,
                SamplerConst.SEED.value)
            self.chunk_size = kwargs.get(
                SamplerConst.CHUNK_SIZE.name,
                SamplerConst.CHUNK_SIZE.value)
            self.down_sample = kwargs.get(
                SamplerConst.DOWN_SAMPLE.name,
                SamplerConst.DOWN_SAMPLE.value)
            if num_replicas is None:
                if not dist.is_available():
                    raise RuntimeError("Requires distributed package to be available")
                num_replicas = dist.get_world_size()
            if rank is None:
                if not dist.is_available():
                    raise RuntimeError("Requires distributed package to be available")
                rank = dist.get_rank()
            assert num_replicas > 0 and rank >= 0, ("num_replicas must > 0 and "
                    " rank should >= 0")
            if num_replicas == 1 and rank != 0:
                logger.info(f"since num_replicas = {num_replicas}, set origin"
                        f" rank {rank} to 0")
                rank = 0
            self.group_size = kwargs.get(*SamplerConst.GROUP_SIZE)
            self.group_size = min(self.group_size, num_replicas)
            assert num_replicas % self.group_size == 0
            num_replicas = num_replicas // self.group_size
            self.dataset = dataset
            self.num_replicas = num_replicas
            self.rank = rank
            self.start_sample_idx = None
            self.end_sample_idx = None
            self.set_epoch(0)

        def __iter__(self):
            for idx in range(0, self.num_samples, self.batch_size):
                yield self.indices[idx:idx+self.batch_size]

        def __len__(self):
            return math.ceil(self.num_samples / self.batch_size)

        def set_epoch(self, epoch):
            self.epoch = epoch
            self.start_sample_idx = None
            self.end_sample_idx = None
            if self.shuffle:
                random.seed(self.seed + self.epoch)
                self.full_idx = [i for i in range(0, len(self.dataset), self.down_sample)]
                self.num_samples = int(math.ceil(len(self.full_idx) * 1.0 / self.num_replicas))
                if self.batch_size <= 0 or self.batch_size > self.num_samples:
                    self.batch_size = self.num_samples
                self.total_size = self.num_samples * self.num_replicas
                random.shuffle(self.full_idx)
                indices = self.full_idx + self.full_idx[:(self.total_size - len(self.full_idx))]
                assert len(indices) == self.total_size
                indices = indices[self.rank:self.total_size:self.num_replicas]
            else:
                self.full_idx = [i for i in range(0, len(self.dataset), self.down_sample)]
                self.total_len = len(self.full_idx)
                samples_for_node = self.total_len // self.num_replicas
                remain_samples = self.total_len % self.num_replicas
                start_idx = self.rank * samples_for_node + min(remain_samples, self.rank)
                end_idx = min(start_idx + samples_for_node + int(remain_samples > self.rank), self.total_len)
                assert end_idx > start_idx, "at least 1 sample exists on this shard"
                indices = self.full_idx[start_idx:end_idx]
                self.start_sample_idx = start_idx
                self.end_sample_idx = end_idx
            self.num_samples = len(indices)
            self.indices = indices






