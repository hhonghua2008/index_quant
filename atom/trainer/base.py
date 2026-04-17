



from atom.runner.constants import RunnerConst


class TrainerBase:


    def __init__(self, ctx, model, loss_func, optim):
        self.ctx = ctx
        self.epoch = 0
        self.max_epochs = ctx.config.get(
            RunnerConst.MAX_EPOCHS.value)
        self.model = model
        self.optim = optim
        self.loss_func = loss_func
