



import torch
import contextlib as cl


class GradScalerBase:


    def __init__(self, ctx):
        self.ctx = ctx

class _NullScaler:


    def __init__(self):
        pass

    def scale(self, loss):
        return loss

    def step(self, optim):
        optim.step()

    def update(self):
        pass


class GeneralScaler(GradScalerBase):


    def __init__(self, ctx):
        super(GeneralScaler, self).__init__(ctx)
        if self.ctx.args.amp:
            self._scaler = torch.cuda.amp.GradScaler()
            self.context = torch.cuda.amp.autocast
        else:
            self._scaler = _NullScaler()
            self.context = cl.nullcontext

    def scale(self, loss):
        return self._scaler.scale(loss)

    def step(self, optim):
        self._scaler.step(optim)

    def update(self):
        self._scaler.update()

