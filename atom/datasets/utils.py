


import os
import torch
import numpy as np
import warnings

from atom.utils.error import InitError
from atom.utils.atom_logger import get_logger
from atom.utils.common import find_all_files
from atom.utils.common import ConstTuple


logger = get_logger()


class DataSetConst:

    DIM = ConstTuple("dim", "|")
    NAME = ConstTuple("name", None)
    DTYPE = ConstTuple("dtype", "float32")
    FLOAT32_TO_BYTE_SCALER = ConstTuple(None, 4)

    DATA = ConstTuple("data", None)
    DATA_TYPE = ConstTuple("data_type", None)
    DATA_PATH = ConstTuple("data_path", None)
    DATA_PATTERN = ConstTuple("data_pattern", None)
    SAMPLE_BY_BATCH = ConstTuple("sample_by_batch", True)

    IB = ConstTuple("ib", None)
    CSV = ConstTuple("csv", None)
    NPY = ConstTuple("npy", None)
    MDMM = ConstTuple("mdmm", None)
    VALID = ConstTuple("valid", None)
    MDNPY= ConstTuple("mdnpy", None)
    REDIS = ConstTuple("redis", None)
    REDIS_CLIENT = ConstTuple("redis_client", None)
    KSPEED = ConstTuple("kspeed", None)
    PARQUET = ConstTuple("parquet", None)
    MDPQ = ConstTuple("mdpq", None)
    MMAP = ConstTuple("mmap", None)


    USERNAME = ConstTuple("username", None)
    PASSWORD = ConstTuple("password", None)

    
    SEQ_LEN = ConstTuple("seq_len", 1)
    VALID_LEN = ConstTuple("valid_len", None)
    IS_CS = ConstTuple("is_cs", False)
    WINDOW = ConstTuple("window", False)
    DROP_IF_ALL = ConstTuple("drop_if_all", True)
    SHAPE = ConstTuple("shape", None)
    VALID = ConstTuple("valid", None)
    VALID_FROM_PATH_ONLY = ConstTuple("valid_from_path_only", False)
    START_IDX = ConstTuple("start_idx", 0)
    END_IDX = ConstTuple("end_idx", 0)


    SKIP_EMPTY_TICK = ConstTuple("skip_empty_tick", False)


    IPLIST = ConstTuple("iplist", None)


    BATCH_SIZE = ConstTuple("batch_size", None)
    SUBDATASET_LIST = ConstTuple("subdataset_list", None)
    SUBDATASET_TYPE = ConstTuple("subdataset_type", None)
    EXPAND_FACTOR = ConstTuple("expand_factor", 1)
    SUBDATA_INFO = ConstTuple("subdata_info", None)
    MAIN_SUBGROUP = ConstTuple("main_subgroup", "")


    SUPERDATASET_SAMPLE_LIST = ConstTuple("sample_list", [])


















def parse_valid(valid_matrix, seq_len, valid_len, window, drop_if_all, is_cs, start_idx, end_idx):
    
    valid = torch.nn.functional.pad(valid_matrix[:end_idx], (0, 0, -start_idx, 0), value = 0)
    valid = valid[seq_len-valid_len:]
    valid = (valid != 0.0).to(valid.dtype)
    gap = 1 if window else seq_len

    if is_cs:
        valid = torch.max_pool2d(
            valid.unsqueeze(0), kernel_size = (valid_len, valid.shape[1]), stride = (gap, 1)).squeeze(0)
    else:
        valid = torch.max_pool2d(
            valid.unsqueeze(0), kernel_size = (valid_len, 1), stride = (gap, 1)).squeeze(0)
    if drop_if_all:
        index_mapping = torch.nonzero(valid, as_tuple = False)
    else:
        index_mapping = torch.nonzero(torch.ones_like(valid), as_tuple = False)
    index_mapping[:, 0] *= gap
    index_mapping[:, 0] += seq_len - 1 + start_idx

    return index_mapping


def extend_index_with_seq_len(index, index_mapping, shape, seq_len, num_stocks,
        cs = False, backward = False):
    




    indexs, invalid_tag = [], []
    if cs:
        size_sample = seq_len * num_stocks
    else:
        size_sample = seq_len

    if backward:
        for i, idx in enumerate(index):
            if cs:
                di = idx
                ii = 0
                temp_indexs = range(max(0, di + 1 - seq_len) * num_stocks, (di + 1) * num_stocks)
                temp_indexs = list(temp_indexs)
                garbage_indexs = np.random.randint(
                    0, shape[0] * shape[1], size = (max(0, seq_len - di - 1) * num_stocks, )).tolist()
            else:
                di = idx // num_stocks
                ii = idx % num_stocks
                temp_indexs = range(
                    max(0, di + 1 - seq_len) * num_stocks + ii,
                    (di + 1) * num_stocks + ii,
                    num_stocks
                )
                temp_indexs = list(temp_indexs)
                garbage_indexs = np.random.randint(
                    0, shape[0] * shape[1], size = (max(0, seq_len - di - 1), )).tolist()
            temp_indexs = garbage_indexs + temp_indexs
            indexs += temp_indexs
            invalid_tag += list(range(i * size_sample, i * size_sample + len(garbage_indexs)))

    else:
        for i, idx in enumerate(index):
            di, ii = index_mapping[idx]
            di = di.item()
            ii = ii.item()
            if not cs:
                temp_indexs = range(
                    max(0, di + 1 - seq_len) * num_stocks + ii,
                    (di + 1) * num_stocks + ii,
                    num_stocks
                )
                temp_indexs = list(temp_indexs)
                garbage_indexs = np.random.randint(
                    0, shape[0] * shape[1], size = (max(0, seq_len - di - 1), )).tolist()
            else:
                temp_indexs = range(max(0, di + 1 - seq_len) * num_stocks, (di + 1) * num_stocks)
                temp_indexs = list(temp_indexs)
                garbage_indexs = np.random.randint(
                    0, shape[0] * shape[1], size = (max(0, seq_len - di - 1) * num_stocks, )).tolist()
            temp_indexs = garbage_indexs + temp_indexs
            indexs += temp_indexs
            invalid_tag += list(range(i * size_sample, i * size_sample + len(garbage_indexs)))
    if len(invalid_tag) != 0:
        warnings.warn(f"get an invalid data, this might happened when start_idx of the dataset < 0")
    return indexs, invalid_tag


def reshape_sample(data, batch_size, seq_len, num_stocks, sample_by_batch, is_cs):



    data_shape = data.shape[1:]
    if is_cs:
        data = data.reshape(batch_size, seq_len, num_stocks, *data_shape).transpose(2, 1)
    if sample_by_batch:
        data = data.reshape(-1, seq_len, *data_shape)
    return data
    

class NonCacheDataSetContext:














    _REQUIRED_PARAM = [
        DataSetConst.DATA_PATH.name,
        DataSetConst.DATA_PATTERN.name,
        DataSetConst.DATA_TYPE.name
    ]

    def __init__(self, **kwargs):

        for param in self._REQUIRED_PARAM:
            if param not in kwargs:
                raise ValueError(f"{param} param is required for {__name__}")
        self.data_path = kwargs[DataSetConst.DATA_PATH.name]
        self.data_type = kwargs[DataSetConst.DATA_TYPE.name].lower()
        self.data_pattern = kwargs[DataSetConst.DATA_PATTERN.name]
        if self.data_type != DataSetConst.IB.name:
            self.path_list = find_all_files(
                self.data_path, self.data_pattern)
            if len(self.path_list) == 0:
                raise Exception(
                    "not dat file found with path: {} and pattern: {}".format(
                    self.data_path, self.data_pattern))
            else:
                logger.info("%d dat file will be load with data_pattern=%s" % (
                    len(self.path_list),
                    os.path.join(self.data_path, self.data_pattern)))
        if self.data_type == DataSetConst.MMAP.name:
            if DataSetConst.SHAPE.name not in kwargs:
                raise ValueError("shape is required for mmap file dataset")
            self.shape = kwargs[DataSetConst.SHAPE.name]
            if DataSetConst.DTYPE.name not in kwargs:
                raise ValueError("dtype data type is required for mmap file dataset")
            self.dtype = kwargs[DataSetConst.DTYPE.name]




