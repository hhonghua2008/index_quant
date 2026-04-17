



from atom.runner.constants import RunnerConst


class BestMetric:


    def __init__(self, ctx):
        self.save_best = ctx.config.get(
            RunnerConst.SAVE_BEST.value)
        self.name = None
        if self.save_best:
            self.name = ctx.config.get(
                RunnerConst.SAVE_BEST_METRIC.value)
        if self.name is None:
            self.name = RunnerConst.TOTAL_LOSS.value

        self.is_bigger_better = self.save_best >= 0

        if self.name == RunnerConst.TOTAL_LOSS.value:
            self.is_bigger_better = False
        self.value = None

    def state_dict(self):
        return self.value

    def load_state_dict(self, state_dict):
        if self.save_best:
            self.value = state_dict

    def __eq__(self, other):
        if other.value is None or self.value is None:
            return False
        else:
            return self.value == other.value

    def __ne__(self, other):
        if self.value is None or other.value is not None:
            return True
        else:
            return self.value != other.value

    def update(self, summary):
        if not self.save_best:
            return
        if self.is_bigger_better:
            if self.value is None or self.value < summary[self.name]:
                self.value = summary[self.name]
        else:
            if self.value is None or self.value > summary[self.name]:
                self.value = summary[self.name]



