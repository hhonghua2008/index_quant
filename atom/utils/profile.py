



import time
import torch

from collections import defaultdict 


PROFILE_RECORD_COUNT = 16


class TimeTracer:

    def __init__(self, phase, epoch, batch_idx, need_trace):
        self.need_trace = need_trace
        if not self.need_trace:
            return
        self.fields = defaultdict(float)
        self.phase = phase
        self.epoch = epoch
        self.store = list()
        self.batch_idx = batch_idx
        self.start_time = time.time()

    def update(self, field):
        if not self.need_trace:
            return

        self.fiels[field] += time.time() - self.start_time
        self.start_time = time.time()

    def reset(self):
        if not self.need_trace:
            return
        self.fields = defaultdict(float)

    def store_and_reset(self, batch_idx):
        if not self.need_trace:
            return
        res = {
            "phase": self.phase,
            "epoch": self.epoch,
            "batch_idx": self.batch_idx
        }
        res.update(**self.fields)
        self.store.append(res)
        self.reset()
        self.start_time = time.time()
        self.batch_idx = batch_idx
        return res

    def to_csv(self, filename):
        if not self.need_trace:
            return
        import pandas as pd
        pd.DataFrame(self.store).to_csv(filename, index = False)
        self.start_time = time.time()


def get_profile(file_path, n_wait = 1, n_warmup = 1, n_active = 2):
    global PROFILE_RECORD_COUNT
    PROFILE_RECORD_COUNT = max(
        PROFILE_RECORD_COUNT,
        2 * (n_wait + n_warmup + n_active))
    return torch.profiler.profile(
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA],
        schedule = torch.profiler.schedule(
            wait = n_wait, warmup = n_warmup, active = n_active),
        on_trace_ready = torch.profiler.tensorboard_trace_handler(file_path)
    )





