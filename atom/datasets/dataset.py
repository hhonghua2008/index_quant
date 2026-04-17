


import json
import os
import torch
import numpy as np

from atom.datasets.metaset import MetaSetBase
from atom.datasets.metaset import PlainMetaSet

from atom.utils.data import load_data
from atom.utils.atom_logger import get_logger
from atom.utils.error import (
    AuthenticationError, InitError)

from atom.utils.common import set_required_params
from atom.utils.common import get_subclass_by_name
from atom.utils.common import ConstValue, ConstTuple

from atom.datasets.utils import parse_valid
from atom.datasets.utils import DataSetConst
from atom.datasets.utils import reshape_sample
from atom.datasets.utils import extend_index_with_seq_len

# 尝试导入日期转换函数（可选，向后兼容）
try:
    from atom.utils.metadata import convert_date_to_indices
    DATE_CONVERSION_AVAILABLE = True
except ImportError:
    DATE_CONVERSION_AVAILABLE = False


logger = get_logger()


class _DataSetPlaceHolder():



    def __init__(self, **kwargs):
        pass

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class DataSetBase(torch.utils.data.Dataset):
























    def __init__(self, **kwargs):
        super(DataSetBase, self).__init__()
        self.data = _DataSetPlaceHolder(**kwargs)

    def __getitem__(self, index):
        if isinstance(index, int):
            index = [index]
        res = self.data[index]
        return dict(index = torch.IntTensor(index), samples = res, mask = torch.ones(1))

    def __len__(self):
        return len(self.data)







































class MultiDimDataSet(DataSetBase):





    def __init__(self, **kwargs):
        super(MultiDimDataSet, self).__init__(**kwargs)
        self.data = None
        self.shape = None
        self.initialized_data(**kwargs)
        self.num_days = self.shape[0]
        self.num_stocks = self.shape[1]
        self.sample_by_batch = kwargs.get(*DataSetConst.SAMPLE_BY_BATCH)


        valid_path = kwargs.get(*DataSetConst.VALID)
        assert valid_path is not None, "for MultiDimDataSet, valid is required"
        data_shape = (self.num_days, self.num_stocks)
#        self.valid = torch.tensor(np.load(valid_path), device = 'cuda').float()
        self.valid = torch.tensor(np.load(valid_path), device = 'cpu').float()
        assert data_shape == (self.valid.shape[0], self.valid.shape[1]), \
            f"data.shape{data_shape} and " \
            f"valid.shape{tuple(self.valid.shape[:2])} is not same"


        self.is_cs = kwargs.get(*DataSetConst.IS_CS)
        self.seq_len = kwargs.get(*DataSetConst.SEQ_LEN)
        
        # 支持从日期转换为索引（优先），如果没有日期配置则使用索引（向后兼容）
        if DATE_CONVERSION_AVAILABLE:
            # 尝试从数据路径获取（从 subdataset_list 中查找）
            data_path = None
            subdataset_list = kwargs.get(*DataSetConst.SUBDATASET_LIST)
            if subdataset_list:
                # 查找第一个 subdataset 的数据路径
                for item in subdataset_list:
                    for name, subconfig in item.items():
                        if 'data_path' in subconfig:
                            data_path = subconfig.get('data_path')
                            # 如果是目录，尝试查找 .npy 文件
                            if os.path.isdir(data_path):
                                import glob
                                npy_files = glob.glob(os.path.join(data_path, '*.npy'))
                                if npy_files:
                                    data_path = npy_files[0]
                                    break
                            break
                    if data_path:
                        break
            
            # 尝试从日期转换为索引
            try:
                start_idx, end_idx = convert_date_to_indices(
                    kwargs,
                    data_path=data_path,
                    default_start_idx=kwargs.get(*DataSetConst.START_IDX),
                    default_end_idx=self.num_days
                )
                self.start_idx = start_idx
                self.end_idx = end_idx
                if kwargs.get('start_date') or kwargs.get('end_date'):
                    logger.info(f"Converted dates to indices: start_date={kwargs.get('start_date')}, end_date={kwargs.get('end_date')} -> start_idx={start_idx}, end_idx={end_idx}")
            except Exception as e:
                # 如果转换失败，回退到使用索引配置
                logger.warning(f"Failed to convert dates to indices: {e}, falling back to index configuration")
                self.start_idx = kwargs.get(*DataSetConst.START_IDX)
                self.end_idx = kwargs.get(DataSetConst.END_IDX.name, self.num_days)
        else:
            # 向后兼容：直接使用索引配置
            self.start_idx = kwargs.get(*DataSetConst.START_IDX)
            self.end_idx = kwargs.get(DataSetConst.END_IDX.name, self.num_days)
        self._num_valid_days = min(self.end_idx, len(
            self.valid)) - self.start_idx - self.seq_len + 1
        logger.info("Number of days to use: %d, start_idx: %d, end_idx %d" % (self._num_valid_days, self.start_idx, self.end_idx))
        logger.info("Number of stocks to use: %d" % self.num_stocks)

        
        self.window = kwargs.get(DataSetConst.WINDOW.name,
                                DataSetConst.WINDOW.value)
        self.drop_if_all = kwargs.get(
            DataSetConst.DROP_IF_ALL.name, DataSetConst.DROP_IF_ALL.value)
        self.valid_len = kwargs.get(DataSetConst.VALID_LEN.name, self.seq_len)
        assert self.valid_len <= self.seq_len, "valid_len must be no longer than seq_len"
        self.index_mapping = parse_valid(
            self.valid, self.seq_len, self.valid_len, self.window, self.drop_if_all,
            self.is_cs, self.start_idx, self.end_idx
        )


        self.valid = self.valid.reshape(-1).cpu().share_memory_()
        self.index_mapping = self.index_mapping.cpu().share_memory_()
        torch.cuda.empty_cache()
        self.num_samples = len(self.index_mapping)
        logger.info("number of samples: %d" % self.num_samples)

    def initialze_data(self, **kwargs):


        self.data = PlainMetaSet(**kwargs)
        self.shape = self.data.shape

    def __getitem__(self, index):
        if isinstance(index, int):
            index = [index]
        indexs, invalid_tag = extend_index_with_seq_len(
            index, self.index_mapping, self.shape, self.seq_len,
            self.num_stocks, self.is_cs)
        valid = self.valid[index]
        valid[invalid_tag] = 0.
        valid = reshape_sample(
            valid, len(index), self.seq_len,
            self.num_stocks, self.sample_by_batch, self.is_cs)
        result = self.data.get(
            index = indexs,
            invalid_tag = invalid_tag)
        result = reshape_sample(
            result, len(index), self.seq_len,
            self.num_stocks, self.sample_by_batch, self.is_cs)
        return dict(index = torch.IntTensor(index), samples = result, mask = valid)

    def __len__(self):
        return self.num_samples

    @property
    def num_valid_days(self):
        return self._num_valid_days


class SuperDataSet(MultiDimDataSet):
    






    def __init__(self, **kwargs):
        super(SuperDataSet, self).__init__(**kwargs)

    def initialized_data(self, **kwargs):
        is_cs = kwargs.get(*DataSetConst.IS_CS)
        seq_len = kwargs.get(*DataSetConst.SEQ_LEN)
        batch_size = kwargs.get(*DataSetConst.BATCH_SIZE)
        subdataset_list = kwargs.get(*DataSetConst.SUBDATASET_LIST)
        self.sample_list = kwargs.get(*DataSetConst.SUPERDATASET_SAMPLE_LIST)
        self.data = {}
        num_days = None
        num_stocks = None
        for item in subdataset_list:
            subdataset_name = list(item.keys())[0]
            subdataset_config = item[subdataset_name]
            subdataset_type = subdataset_config.get(
                *DataSetConst.SUBDATASET_TYPE)

            assert subdataset_config.get(DataSetConst.IS_CS.name, is_cs) == is_cs, \
                f"all subdataset must in same pattern, is_cs = {is_cs}"
            assert subdataset_config.get(DataSetConst.SEQ_LEN.name, seq_len) == seq_len, \
                f"all subdataset must in same pattern, seq_len = {seq_len}"
            subdataset_config[DataSetConst.IS_CS.name] = is_cs
            subdataset_config[DataSetConst.SEQ_LEN.name] = seq_len
            subdataset_config[DataSetConst.BATCH_SIZE.name] = batch_size
            data = get_subclass_by_name(MetaSetBase, subdataset_type)(
                **subdataset_config)

            if hasattr(data, 'num_days'):
                if num_days is None:
                    num_days = data.num_days
                assert num_days == data.num_days, \
                    f"num_days in all sub-datasets should be same, but got {num_days} and {data.num_days}"
            if hasattr(data, 'num_stocks'):
                if num_stocks is None:
                    num_stocks = data.num_stocks
                assert num_stocks == data.num_stocks, \
                    f"num_stocks in all sub-datasets should be same, but got {num_stocks} and {data.num_stocks}"
            self.data[subdataset_name] = data
#            logger.info(f'data {subdataset_name} shape: {data.shape}')

        self.shape = [num_days, num_stocks, -1]

    def __getitem__(self, index):
        if isinstance(index, int):
            index = [index]
        indexs, invalid_tag = extend_index_with_seq_len(
            index, self.index_mapping, self.shape, self.seq_len,
            self.num_stocks, self.is_cs)
        valid = self.valid[index]
#        logger.info(f'valid shape = {valid.shape}')
        valid[invalid_tag] = 0.
        valid = reshape_sample(
            valid, len(index), self.seq_len,
            self.num_stocks, self.sample_by_batch, self.is_cs)
#        logger.info(f'after reshape_sample, valid shape = {valid.shape}')
        result = {
            "index": indexs,
            "invalid_tag": invalid_tag
        }
        for name, data in self.data.items():
            result[name] = data.get(**result)
        final_result = {}
        data_to_concat = []
        for name, data in result.items():
            if name not in self.data:
                continue
            assert name not in ['mask'], f"{name} is an Atom Keyword"
#            logger.info(f'data {name} shape = {data.shape}')
            if isinstance(self.data[name], PlainMetaSet):
                data = reshape_sample(
                    data, len(index), self.seq_len,
                    self.num_stocks, self.sample_by_batch, self.is_cs)
#                logger.info(f'after reshape, data {name} shape = {data.shape}')
            final_result[name] = data
            if name in self.sample_list:
                data_to_concat.append(data)
        if len(data_to_concat) > 0:
            final_result['samples'] = torch.cat(data_to_concat, dim = -1)
        final_result['mask'] = valid
        final_result['index'] = torch.IntTensor(index)
        assert "samples" in final_result, "dataset 'samples' must exists in definition"
        return dict(final_result)


class FlattenIndexDataSet(DataSetBase):

    def __init__(self, **kwargs):
        super(FlattenIndexDataSet, self).__init__(**kwargs)
        self.data = {}
        self.sample_list = kwargs.get(*DataSetConst.SUPERDATASET_SAMPLE_LIST)
        self.subdataset_list = kwargs.get(*DataSetConst.SUBDATASET_LIST)
        self.seq_len = kwargs.get(*DataSetConst.SEQ_LEN)
        self.target_label_idx = int(kwargs.get("target_label_idx", 0))
        if self.seq_len != 1:
            raise AssertionError("FlattenIndexDataSet currently only supports seq_len = 1")
        self.drop_if_all = kwargs.get(
            DataSetConst.DROP_IF_ALL.name, DataSetConst.DROP_IF_ALL.value)
        self._init_subdatasets(**kwargs)
        self._init_valid_and_indices(**kwargs)

    def _find_data_path(self):
        for item in self.subdataset_list or []:
            for _, subconfig in item.items():
                data_path = subconfig.get('data_path')
                if data_path:
                    if os.path.isdir(data_path):
                        import glob
                        npy_files = glob.glob(os.path.join(data_path, '*.npy'))
                        if npy_files:
                            return npy_files[0]
                    return data_path
        return None

    def _resolve_date_range(self, **kwargs):
        if DATE_CONVERSION_AVAILABLE:
            try:
                start_idx, end_idx = convert_date_to_indices(
                    kwargs,
                    data_path=self._find_data_path(),
                    default_start_idx=kwargs.get(*DataSetConst.START_IDX),
                    default_end_idx=self.num_days,
                )
                return start_idx, end_idx
            except Exception as e:
                logger.warning(
                    f"Failed to convert dates to indices: {e}, falling back to index configuration")
        start_idx = kwargs.get(*DataSetConst.START_IDX)
        end_idx = kwargs.get(DataSetConst.END_IDX.name, self.num_days)
        return start_idx, end_idx

    def _init_subdatasets(self, **kwargs):
        batch_size = kwargs.get(*DataSetConst.BATCH_SIZE)
        num_days = None
        num_stocks = None
        for item in self.subdataset_list or []:
            subdataset_name = list(item.keys())[0]
            subdataset_config = dict(item[subdataset_name])
            subdataset_type = subdataset_config.get(*DataSetConst.SUBDATASET_TYPE)
            subdataset_config[DataSetConst.SEQ_LEN.name] = 1
            subdataset_config[DataSetConst.BATCH_SIZE.name] = batch_size
            data = get_subclass_by_name(MetaSetBase, subdataset_type)(**subdataset_config)
            if num_days is None:
                num_days = data.num_days
                num_stocks = data.num_stocks
            assert num_days == data.num_days, "num_days in all sub-datasets should be same"
            assert num_stocks == data.num_stocks, "num_stocks in all sub-datasets should be same"
            self.data[subdataset_name] = data
        self.num_days = num_days
        self.num_stocks = num_stocks
        self.shape = [self.num_days, self.num_stocks, -1]

        if 'label' not in self.data:
            raise AssertionError("FlattenIndexDataSet requires a subdataset named 'label'")
        self.label_width_per_stock = self.data['label'].shape[-1]

    def _init_valid_and_indices(self, **kwargs):
        valid_path = kwargs.get(*DataSetConst.VALID)
        assert valid_path is not None, "FlattenIndexDataSet requires valid"
        self.valid_by_stock = torch.tensor(np.load(valid_path), device='cpu').float()
        assert self.valid_by_stock.shape[:2] == (self.num_days, self.num_stocks), \
            f"valid shape {tuple(self.valid_by_stock.shape[:2])} mismatch with {(self.num_days, self.num_stocks)}"

        self.start_idx, self.end_idx = self._resolve_date_range(**kwargs)
        day_valid = self.valid_by_stock[self.start_idx:self.end_idx]
        if self.drop_if_all:
            keep = torch.any(day_valid != 0.0, dim=1)
            self.index_mapping = torch.nonzero(keep, as_tuple=False).squeeze(1) + self.start_idx
        else:
            self.index_mapping = torch.arange(self.start_idx, self.end_idx)
        self.index_mapping = self.index_mapping.cpu().share_memory_()
        self.num_samples = len(self.index_mapping)
        self._num_valid_days = self.num_samples
        logger.info(
            f"FlattenIndexDataSet days: {self.num_days}, "
            f"stocks: {self.num_stocks}, samples: {self.num_samples}"
        )

    def _day_slice(self, metaset, day_idx):
        start = day_idx * self.num_stocks
        end = start + self.num_stocks
        return torch.as_tensor(metaset.data[start:end]).float()

    def __getitem__(self, index):
        if isinstance(index, int):
            index = [index]
        day_indices = self.index_mapping[index]
        batch_samples = []
        batch_labels = []
        batch_masks = []
        for day_idx in day_indices.tolist():
            sample_parts = []
            for name in self.sample_list:
                if name == "label":
                    continue
                if name not in self.data:
                    continue
                day_block = self._day_slice(self.data[name], day_idx)
                sample_parts.append(day_block.reshape(-1))
            if len(sample_parts) == 0:
                raise AssertionError("dataset 'samples' must exists in definition")
            batch_samples.append(torch.cat(sample_parts, dim=-1))

            label_block = self._day_slice(self.data["label"], day_idx)
            if label_block.dim() == 2:
                if self.target_label_idx >= label_block.shape[1]:
                    raise AssertionError(
                        f"target_label_idx={self.target_label_idx} out of range for label shape {tuple(label_block.shape)}"
                    )
                label_block = label_block[:, self.target_label_idx]
            batch_labels.append(label_block.reshape(-1))

            day_mask = self.valid_by_stock[day_idx]
            batch_masks.append(day_mask.float())

        return {
            "index": torch.IntTensor(index),
            "samples": torch.stack(batch_samples, dim=0),
            "label": torch.stack(batch_labels, dim=0),
            "mask": torch.stack(batch_masks, dim=0),
        }

    def __len__(self):
        return self.num_samples

    @property
    def num_valid_days(self):
        return self._num_valid_days


