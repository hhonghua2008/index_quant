



import os
import json
import torch
import numpy as np

from atom.datasets.utils import DataSetConst
from atom.datasets.utils import NonCacheDataSetContext

from atom.utils.atom_logger import get_logger
from atom.utils.common import set_required_params


logger = get_logger()


class SubDataSetBase:
    def __init__(self, **kwargs):

        self.data = None
        self.shape = None



        sub_valid_path = kwargs.get(DataSetConst.VALID.name)
        if sub_valid_path is not None:
            self.valid = torch.tensor(np.load(sub_valid_path)).float()

        self.initialize_data(**kwargs)

    def initialize_data(self, **kwargs):


        raise NotImplementedError


    def pad_with_global_valid(self, global_valid: torch.Tensor):

        index = torch.nonzero(global_valid, as_tuple = False).squeeze(1)
        assert self.valid.shape[0] == index.shape[1]

        valid_target = torch.zeros(
            global_valid.shape[0], *self.valid.shape[1:])
        valid_target[index] = self.valid

        self.original_valid = self.valid
        self.valid = valid_target

    def __getitem__(self, index):
        return self.data[index]





































class MultiDimNumpyDataSet(SubDataSetBase):
    def __init__(self, **kwargs):
        super(MultiDimNumpyDataSet, self).__init__(**kwargs)

    def initialize_data(self, **kwargs):
        ctx = NonCacheDataSetContext(**kwargs)
        assert ctx.data_type == DataSetConst.MDNPY.name, "Dataset name is not mdnpy"
        self.data = kwargs.get(*DataSetConst.DATA)
        if self.data is None:
            self.data = torch.cat([
                torch.as_tensor(np.load(f)) for f in ctx.path_list])
            logger.warning("mdnpy data load degrades into disk mode")

        self.shape = self.data.shape
        if self.data.dim() > 2:
            self.data = self.data.reshape(-1, self.shape[-1])
        else:
            self.data = self.data.reshape(-1)



























class MultiDimMemMapDataSet(SubDataSetBase):











    _REQUIRED_PARAM = [DataSetConst.SHAPE]
    
    def __init__(self, **kwargs):
        super(MultiDimMemMapDataSet, self).__init__(**kwargs)

    def initialize_data(self, **kwargs):
        set_required_params(
            self, kwargs, MultiDimMemMapDataSet._REQUIRED_PARAM)
        ctx = NonCacheDataSetContext(**kwargs)
        assert ctx.data_type == DataSetConst.MDMM.name, "Dataset name is not mdmm"
        assert len(ctx.path_list) == 1, "MDMM only supports 1 input file"
        dtype = kwargs.get(DataSetConst.DTYPE.name, DataSetConst.DTYPE.value)

        shape = (np.prod(self.shape[:-1]), self.shape[-1])
        self.data = np.memmap(
            ctx.path_list[0], offset = 0,
            dtype = dtype, mode = 'r', shape = shape)

