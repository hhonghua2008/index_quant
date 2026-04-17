



import abc
import os

from atom.models.basemodel import BaseModel


class ExporterBase:


    def __init__(self, ctx):
        pass


class ModelExporterBase(abc.ABC):


    def __init__(self, ctx):
        self.device = ctx.device
        os.makedirs(ctx.args.export_path, exist_ok = True)
        self.filename = os.path.join(ctx.args.export_path,
                f"{ctx.model_name}.{ctx.args.format}")
        self.data = ctx.args.data
        self.ctx = ctx

    @abc.abstractmethod
    def execute(self, model: BaseModel) -> None:
        raise NotImplementedError
