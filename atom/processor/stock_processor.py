



import os
import torch

from atom.runner.common import *
from atom.runner.constants import RunnerConst
from atom.processor.base import ProcessorBase


class StockPreProcessor(ProcessorBase):


    def __init__(self, ctx):
        super(StockPreProcessor, self).__init__(ctx)




    def __call__(self, inputs):








        inputs.samples = inputs.samples.to(
            self.device, non_blocking = self.pin_memory)
        inputs.mask = inputs.mask.to(
            self.device, non_blocking = self.pin_memory)
        return inputs


class StockAfterProcessor(ProcessorBase):


    def __init__(self, ctx):
        super(StockAfterProcessor, self).__init__(ctx)
    
    def __call__(self, inputs):
        return inputs
