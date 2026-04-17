



from atom.exporter.base import ExporterBase
from atom.exporter.base import ModelExporterBase
from atom.exporter.result_exporter import ResultExporter


def get_model_exporter(ctx):
    return Export2Apollo(ctx)
