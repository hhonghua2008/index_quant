



import os
import torch
import numpy as np

from atom.runner.common import *
from atom.runner.constants import RunnerConst
from atom.processor.base import ProcessorBase

from atom.utils.atom_logger import get_logger


logger = get_logger()

class FretAfterProcessor(ProcessorBase):





    def __init__(self, ctx):
        super(FretAfterProcessor, self).__init__(ctx)
        self.num_targets = ctx.config.get(RunnerConst.NUM_TARGETS.value)
        self.is_fret = ctx.config.get(RunnerConst.RUNNER_TYPE.value) == \
            RunnerConst.FRET.value
        self.is_fauto = ctx.config.get(RunnerConst.RUNNER_TYPE.value) == RunnerConst.FAUTO.value
        if self.is_fauto:
            self.factor_name = ctx.config.get(RunnerConst.FACTOR_NAME.value)
        self.out_nodes = 1

    def valid_pooling(self, feature, out_nodes):
        feat_sum = torch.sum(feature, dim = 0)
        valid_v = torch.where(
            feat_sum != 0,
            torch.full_like(feat_sum, 1),
            torch.full_like(feat_sum, 0))
        transformed_feature = valid_v.repeat(out_nodes, 1)
        return transformed_feature


    def apply_factor_decomposition(self, ret, factor_loading):
        raw_shape = ret.shape
        ret, factor_loading = ret.squeeze(), factor_loading.squeeze()
        spec_ret = torch.full_like(ret, np.nan).to(ret.device)
        factor_ret = torch.full((*spec_ret.shape[:-1], factor_loading.shape[-1]), torch.nan).to(ret.device)
        msk = torch.isfinite(ret)
        if torch.count_nonzero(msk) == 0:
            logger.info("All zero mask encountered")
            return ret
        X = factor_loading[msk]
        column_sum = torch.sum(X, axis = 0)
        nonzero_idx = torch.where(column_sum != 0)[0]
        X = X[:, nonzero_idx]

        R = ret[msk]
        FMP = torch.matmul(torch.inverse(torch.matmul(X.T, X)), X.T)
        factor_ret[nonzero_idx] = torch.matmul(FMP, R)
        spec_ret = ret - torch.matmul(factor_ret[nonzero_idx].unsqueeze(0), factor_loading[:, nonzero_idx].transpose(1, 0))
        spec_ret = spec_ret.reshape(*raw_shape)
        return factor_ret, spec_ret

    def __call__(self, inputs, **kw):
        if self.is_fret:
            inputs.mask = self.valid_pooling(
                inputs.mask, self.out_nodes)
            if self.num_targets > 1:
                inputs.pred = inputs.pred.unsqueeze(0)
        elif self.is_fauto:
            factor_loading = inputs[self.factor_name]

            factor_ret, spec_ret = self.apply_factor_decomposition(inputs.pred, factor_loading)
            inputs.pred = spec_ret
        return inputs

