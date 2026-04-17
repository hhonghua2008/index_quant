


import copy
from atom.runner.common import *
from atom.runner.constants import RunnerConst


class EMAModel:


    def __init__(self, ctx, model):
        model_def = ctx.config.get(RunnerConst.MODEL.value)
        self.alpha = model_def.get(
            RunnerConst.EMA_UPDATE_ALPHA.name, None)
        self.freq = model_def.get(RunnerConst.EMA_FREQ.value, 1)
        self.model = None
        self.ema_count_iter = 0
        if self.alpha is not None:
            self.model = copy.deepcopy(model)

    def state_dict(self):
        if self.alpha is None:
            return None
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        if self.alpha is None:
            return
        self.model.load_state_dict(state_dict)

    def ema_avg(self, new_p, hist_p, alpha):
        return new_p * alpha + hist_p * (1. - alpha)

    def update(self, model):
        self.ema_count_iter += 1
        if self.alpha is None or self.ema_count_iter % self.freq != 0:
            return 
        for hist_p, new_p in zip(self.model.parameters(), model.parameters()):
            new_p_ = new_p.detach().to(hist_p.device)
            hist_p.detach().copy_(self.ema_avg(new_p_, hist_p.detach(), self.alpha))

