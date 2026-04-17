



class EvaluatorBase:





    def __init__(self, ctx, model, loss_func):
        self.ctx = ctx
        self.model = model
        self.loss_func = loss_func
