



from atom.runner.model import EMAModel
from atom.tracer.base import TracerBase
from atom.trainer.base import TrainerBase
from atom.processor.base import ProcessorBase
from atom.evaluator.base import EvaluatorBase
from atom.checkpoint.base import CheckPointBase
from atom.runner.constants import RunnerConst
from atom.utils.common import get_subclass_by_name


def create_trainer(ctx, name = RunnerConst.TRAINER.value, **kw):

    trainer_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    trainer_def = ctx.config.get(trainer_key)
    trainer = get_subclass_by_name(
        TrainerBase, trainer_def)(ctx, **kw)
    return trainer


def create_processor(ctx, name, **kw):

    processor_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    processor_def = ctx.config.get(processor_key)
    processor = get_subclass_by_name(ProcessorBase, processor_def)(
        ctx, **kw)
    return processor


def create_evaluator(ctx, name = RunnerConst.EVALUATOR.value, **kw):

    evaluator_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    evaluator_def = ctx.config.get(evaluator_key)
    evaluator = get_subclass_by_name(EvaluatorBase, evaluator_def)(
        ctx, **kw)
    return evaluator


def create_tracer(ctx, name = RunnerConst.TRACER.value, **kw):

    tracer_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    tracer_def = ctx.config.get(tracer_key)
    tracer = get_subclass_by_name(TracerBase, tracer_def)(
        ctx, **kw)
    return tracer


def create_checkpoint(ctx, name = RunnerConst.CHECKPOINT.value, **kw):

    checkpoint_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    checkpoint_def = ctx.config.get(checkpoint_key)
    checkpoint = get_subclass_by_name(CheckPointBase, checkpoint_def)(
        ctx, **kw)
    return checkpoint


def load_evaluator_model(ctx, model):
    ema_model = EMAModel(ctx, model)
    checkpoint = create_checkpoint(ctx)
    snapshot = checkpoint.load(model, ema_model = ema_model)
    if ema_model.model is None:
        return model
    return ema_model.model


def export_model(ctx, model):
    os.makedirs(ctx.args.export_path, exist_ok = True)
    filename = os.path.join(ctx.args.export_path,
        f"{ctx.model_name}.{ctx.args.export_format}")
    model.eval()
    with torch.no_grad():
        if ctx.args.export_format == RunnerConst.PT.value:
            torch.save(model, filename)
    message = f'export model to {filename} finished'
    logger.info(message)
