



from atom.runner.constants import RunnerConst
from atom.runner.common import get_checkpoint_freq


class CheckPointBase:


    def __init__(self, ctx):
        self.checkpoint_dir = ctx.config.get(
            RunnerConst.CHECKPOINT_DIR.value)
        self.checkpoint_freq = get_checkpoint_freq(ctx)
        self.device = ctx.device
        self.model_name = ctx.model_name
        self.is_the_select_device = ctx.is_the_select_device
