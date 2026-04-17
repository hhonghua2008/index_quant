



import os
import torch

from atom.runner.common import *
from atom.exporter.base import ExporterBase
from atom.runner.constants import RunnerConst

logger = get_logger()
class ResultExporter(ExporterBase):


    def __init__(self, ctx, suffix = None):
        super(ResultExporter, self).__init__(ctx)
        self.local_rank = ctx.args.local_rank
        self.rank = ctx.env.get_world_rank(self.local_rank)
        self.dat_def = get_datadef(ctx, ctx.args.mode)
        self.export_dir = self.dat_def.get(
            RunnerConst.EXPORTER_RESULT_DIR.value, None)
        self.export_per_batch= self.dat_def.get(
            RunnerConst.EXPORTER_RESULT_PER_BATCH.value, -1)
        self.export_extra_content = self.dat_def.get(
            RunnerConst.EXPORTER_EXTRA_CONTENT.value, [])
        self.suffix = ctx.model_name if suffix is None else suffix

    def __call__(self, result, batch_idx, enforce = False):
        if not self.export_dir or self.export_per_batch <= 0:
            return False
        if batch_idx and batch_idx % self.export_per_batch != 0 and not enforce:
            return False
        if len(result.pred) + len(result.target) + len(result.mask) == 0:
            return False
        os.makedirs(self.export_dir, exist_ok = True)

        import pandas as pd

        l = []
        for name, value in result.items():
            if name == 'pred':
                name = 'y_pred'
            elif name == 'target':
                name == 'y_true'
            elif name == 'mask':
                name = 'y_mask'
            elif name not in self.export_extra_content:
                continue
            logger.info(f'export {name}, length = {len(value)}')
            value = torch.cat(value, dim = 0).numpy()
            if value.ndim == 3:
                value = value[:, -1, :]
            elif value.ndim == 1:
                value = value.reshape(-1, 1)
            l.append((name, value))
        for y in l:
            file_name = f"{y[0]}_{self.suffix}_" \
                    f"{self.rank}_{self.local_rank}_{batch_idx}.parquet"
            path = os.path.join(self.export_dir, file_name)
            pd.DataFrame(y[1], columns = [str(i) for i in range(y[1].shape[-1])]).to_parquet(path)
        return True




