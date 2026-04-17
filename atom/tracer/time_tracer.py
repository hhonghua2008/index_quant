



import os
import time
from collections import defaultdict


class TimeTracer:

    def __init__(self, ctx):
        self.phase = ctx.args.mode
        self.model_name = ctx.model_name
        self.need_trace = ctx.args.time_trace
        self.experiment_id = ctx.args.experiment_id
        self.folder = os.path.join(ctx.output_dir, 'profile')
        self.world_rank = ctx.env.get_world_rank(ctx.args.local_rank)

    def reset(self, epoch):
        if not self.need_trace:
            return
        self.epoch = epoch
        self.store = list()
        self.batch_idx = 0
        self.start_time = time.time()
        self.fields = defaultdict(float)

    def update(self, field):
        if not self.need_trace:
            return

        self.fields[field] += time.time() - self.start_time
        self.start_time = time.time()

    def snap(self, batch_idx):
        if not self.need_trace:
            return
        self.store.append({
            'phase': self.phase,
            'epoch': self.epoch,
            'batch_idx': self.batch_idx,
            **self.fields})
        self.fields = defaultdict(float)
        self.start_time = time.time()
        self.batch_idx = batch_idx

    def to_csv(self, filename = None):
        if not self.need_trace:
            return
        os.makedirs(self.folder, exist_ok = True)
        if filename is None:
            filename = os.path.join(
                self.folder,
                "timetrace.{}.{}.{}.{}.{}.csv".format(
                    self.epoch, self.phase,
                    self.model_name, self.experiment_id,
                    self.world_rank))
        import pandas as pd
        pd.DataFrame(self.store).to_csv(filename, index = False)
