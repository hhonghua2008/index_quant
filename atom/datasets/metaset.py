


import torch
import numpy as np
import copy

from atom.utils.common import ConstValue, ConstTuple
from atom.utils.common import set_required_params
from atom.utils.common import get_subclass_by_name

from atom.datasets.utils import DataSetConst
from atom.datasets.utils import reshape_sample
from atom.utils.atom_logger import get_logger
from atom.datasets.sub_dataset import SubDataSetBase



logger = get_logger()

class MetaSetConst:
    SUBDATASET_TYPE = ConstTuple("data_type", None)

    SUBDATASET_DICT = ConstValue({
        DataSetConst.MDNPY.name: "MultiDimNumpyDataSet",
        DataSetConst.MDMM.name: "MultiDimMemMapDataSet",
        DataSetConst.MDPQ.name: "MultiDimParquetDataSet",
        DataSetConst.KSPEED.name: "KSpeedDataSet",
        DataSetConst.REDIS.name: "RedisDataSet",
        DataSetConst.REDIS_CLIENT.name: "RedisClientDataSet",
        DataSetConst.IB.name: "IBDataSet",
        DataSetConst.MMAP.name: "MMapDataSet"
    })

    QUERY_KEY_INDEX = ConstTuple("index", None)
    QUERY_KEY_INVALID_TAG = ConstTuple("invalid_tag", None)
    EXPAND_FACTOR = ConstTuple("expand_factor", None)

    OFFSET = ConstTuple("offset", 0)
    EXPAND_N_SHARES = ConstTuple("n_shares", None)
    LONG_TICKS = ConstTuple("long_ticks", None)
    SHORT_TICKS = ConstTuple("short_ticks", None)



class MetaSetBase:
    def get(self, **kwargs):
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError


class PlainMetaSet(MetaSetBase):



    def __init__(self, **kwargs):
        dataset_type = kwargs[MetaSetConst.SUBDATASET_TYPE.name]
        self.data = get_subclass_by_name(
            SubDataSetBase, MetaSetConst.SUBDATASET_DICT.value.get(dataset_type, dataset_type)
        )(**kwargs)
        self.shape = self.data.shape
        self.num_days = self.shape[0]
        self.num_stocks = self.shape[1]
        logger.info(f"Plain metaset with {self.num_days} days and {self.num_stocks} stocks had been loaded")
        logger.info(f'data shape = {self.data.shape}')

    def get(self, **kwargs):
        index = kwargs[MetaSetConst.QUERY_KEY_INDEX.name]
        invalid_tag = kwargs[MetaSetConst.QUERY_KEY_INVALID_TAG.name]
#        logger.info(f'PlainMetaSet data shape: {self.data.shape}')

        result = torch.as_tensor(self.data[index])
        result[invalid_tag] = 0.
        return result






