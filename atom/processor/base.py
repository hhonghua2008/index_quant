



class ProcessorBase:


    def __init__(self, ctx):
        self.device = ctx.device
        self.pin_memory = ctx.args.pin_memory

    def __call__(self, inputs):
        inputs.samples = inputs.samples.to(
                self.device, non_blocking = self.pin_memory)
        return inputs


class SubdataProcessorBase:


    def __init__(self, ctx):
        self.device = ctx.device
        self.pin_memory = ctx.args.pin_memory
        self.subgroup_names = ['samples']
        for gname in ctx.args.config.get('data.eval.sample_list'):
            self.subgroup_names.append(gname)

    def __call__(self, inputs):
        for name in self.subgroup_names:
            inputs[name] = inputs[name].to(
                    self.device, non_blocking = self.pin_memory)
        return inputs


