



import os
import time
import torch
import warnings
import torch.distributed as dist

from atom.runner.constants import (
    RunnerConst, DATASET_NAME_MAP)

from atom.models.basemodel import BaseModel
from atom.models.optimizer import OptimizerBase
from atom.models.lr_scheduler import NullLRScheduler
from atom.models.lr_scheduler import LRSchedulerBase

from atom.layers.loss import LossBase
from atom.features.transforms import Compose
from atom.sampler.sampler import SamplerBase
from atom.datasets.dataset import DataSetBase

from atom.utils.common import notices
from atom.utils.common import Argument
from atom.utils.common import is_host_up
from atom.utils.error import YamlAttrNotFound
from atom.utils.common import get_subclass_by_name

from atom.utils.atom_logger import get_logger

from torch.nn.parallel import DistributedDataParallel as DDP


logger = get_logger()


def get_checkpoint_freq(ctx, **kw):
    freq = ctx.config.get(RunnerConst.CHECKPOINT_FRQ.value)
    freq = freq.split(RunnerConst.BATCH.value)[0]
    return max(10, int(freq) // ctx.env.world_size)


def create_feature_compose(ctx, **kw):
    features_info = ctx.config.get(RunnerConst.FEATURES.value)
    seperate_featureset = features_info.get(*RunnerConst.SEP_FEATURES)
    if seperate_featureset:

        compose_dict = {}
        for key in ctx.config.get(RunnerConst.ALL_FEATURES.value):
            compose_dict[key] = Compose(
                device = ctx.device,
                all_features = ctx.config.get(RunnerConst.ALL_FEATURES.value)[key],
                feature_defs = ctx.config.get(RunnerConst.FEATURE_DEFS.value)[key],
                all_labels = ctx.config.get(RunnerConst.ALL_LABELS.value)[key],
                label_defs = ctx.config.get(RunnerConst.LABEL_DEFS.value)[key])
        return compose_dict
    else:
        return Compose(
            device = ctx.device,
            all_features = ctx.config.get(RunnerConst.ALL_FEATURES.value),
            feature_defs = ctx.config.get(RunnerConst.FEATURE_DEFS.value),
            all_labels = ctx.config.get(RunnerConst.ALL_LABELS.value),
            label_defs = ctx.config.get(RunnerConst.LABEL_DEFS.value))


def create_model(ctx, **kw):

    logger.info(f"start create_model! model = {ctx.args.mode}, format = {ctx.args.format}")
    if ctx.args.mode == 'export' and ctx.args.format == 'jit':
        import sys
        if 'atom_core' in sys.modules.keys():
            logger.info(f"atom_core already imported somewhere else!")
        elif os.getenv('HIGGS_PATH') is not None:
            logger.info(f"insert higgs_path from env!")
            sys.path.insert(0, os.getenv('HIGGS_PATH'))
        elif os.path.exists("/scratch/ailab_test/meta/higgs/higgs_path.txt"):
            logger.info(f"insert higgs_path from higgs_path.txt!")
            with open('/scratch/ailab_test/meta/higgs/higgs_path.txt', 'r', encoding = 'utf-8') as f:
                for line in f.readlines():
                    logger.info(f"[{line.strip()}] insert into sys.path!")
                    sys.path.insert(0, line.strip())
        import atom_core
    model_def = ctx.config.get(RunnerConst.MODEL.value)
    if type(ctx.compose) is dict:
        feature_def_dict = {}
        all_feature_dict = {}
        for key in ctx.compose:
            feature_def_dict[key] = ctx.compose[key].feature_defs
            all_feature_dict[key] = ctx.compose[key].all_features
        model_def[RunnerConst.FEATURE_DEFS.value.split(".")[-1]] = \
                feature_def_dict

        model = get_subclass_by_name(
            BaseModel, model_def[RunnerConst.TYPE.value])(
                device = ctx.device,
                all_features = all_feature_dict,
                **model_def, **kw)
    else:
        model_def[RunnerConst.FEATURE_DEFS.value.split(".")[-1]] = \
            ctx.compose.feature_defs

        model = get_subclass_by_name(
            BaseModel, model_def[RunnerConst.TYPE.value])(
                device = ctx.device,
                all_features = ctx.config.get(
                    RunnerConst.ALL_FEATURES.value),
                **model_def, **kw)
    return model.to(ctx.device)


def create_optim(ctx, model, **kw):
    model_def = ctx.config.get(RunnerConst.MODEL.value)
    optim = get_subclass_by_name(
        OptimizerBase, model_def[
            RunnerConst.OPTIMIZER.value][
                RunnerConst.TYPE.value])(
        params = filter(lambda p: p.requires_grad, model.parameters()),
        **model_def[RunnerConst.OPTIMIZER.value]).optim
    optim.zero_grad()
    return optim


def create_lr_scheduler(ctx, optim):
    model_def = ctx.config.get(RunnerConst.MODEL.value)
    lr_scheduler_param = model_def.get(*RunnerConst.LR_SCHEDULER)
    if lr_scheduler_param:
        lr_scheduler_type = lr_scheduler_param[RunnerConst.TYPE.value]
        lr_scheduler = get_subclass_by_name(LRSchedulerBase, lr_scheduler_type)(
                optimizer = optim, **lr_scheduler_param)
    else:
        lr_scheduler = NullLRScheduler()
    return lr_scheduler


def create_loss_func(ctx, **kw):
    loss_def = ctx.config.get(
        RunnerConst.MODEL.value)[
            RunnerConst.LOSS_FUNC.value]
    return get_subclass_by_name(
        LossBase, loss_def[RunnerConst.TYPE.value])(**loss_def)


def create_aux_loss_func(ctx, **kw):
    pass








def calc_aux_loss_weight():
    pass





def get_basic_summary(ctx, loss = None, **kw):

    summary = dict()
    summary[RunnerConst.MODEL.value] = ctx.model_name
    summary[RunnerConst.EXPERIMENT_ID.value] = ctx.args.experiment_id
    summary[RunnerConst.WORLD_RANK.value] = \
        ctx.env.get_world_rank(ctx.args.local_rank)
    summary[RunnerConst.TOTAL_LOSS.value] = loss
    return summary


def create_model_by_def():
    pass



























def dist_init(ctx, **kw):

    if dist.is_initialized():
        return True
    sleep_sec, waited_sec, timeout = 2, 0, 600
    while not is_host_up(os.environ["MASTER_ADDR"]):


        if waited_sec > timeout:

            return False
        waited_sec += sleep_sec
        time.sleep(sleep_sec)

    waited_sec = 0
    while 1:
        try:

            
            dist.init_process_group(
                backend = ctx.env.backend,
                world_size = ctx.env.world_size,
                init_method = ctx.env.init_method,
                rank = ctx.env.get_world_rank(ctx.local_rank))

            break
        except ValueError as e:

            
            if waited_sec > timeout:

                return False
            waited_sec += sleep_sec
            time.sleep(2 * sleep_sec)
    return True


def distribute(ctx, model, **kw):
    if ctx.args.parallel == 'fsdp':
        return fsdpdistribute(ctx, model, **kw)
    elif ctx.args.parallel == 'pipe':
        return pipedistribute(ctx, model, **kw)
    else:
        return ddpdistribute(ctx, model, **kw)


def ddpdistribute(ctx, model, **kw):


    dist_init(ctx, **kw)


    if ctx.device == 'cpu':
        return DDP(model, find_unused_parameters = not ctx.args.close_find_unused_parameters)
    else:
        return DDP(model, device_ids = [ctx.device],
                find_unused_parameters = not ctx.args.close_find_unused_parameters)












































def dataset_name_map(ctx, origin):
    if origin in DATASET_NAME_MAP:
        origin = DATASET_NAME_MAP[origin]
    else:
        origin = origin[0].capitalize() + origin[1:]
    return origin


def get_datadef(ctx, mode, **kw):
    dat_obj = ".".join([RunnerConst.DATA.value, mode])
    try:
        dat_def = ctx.config.get(dat_obj)
    except YamlAttrNotFound:
        return None
    batch_size = dat_def[RunnerConst.BATCH_SIZE.value]
    tiny_batch_size = dat_def.get(
        RunnerConst.TINY_BATCH_SIZE.value, batch_size)
    assert batch_size % tiny_batch_size == 0, \
        f"{RunnerConst.BATCH_SIZE.value} {batch_size} must be divided " \
        f"exactly by {RunnerConst.TINY_BATCH_SIZE.value} {tiny_batch_size}"
    num_tiny_batch = batch_size / tiny_batch_size
    dat_def[RunnerConst.BATCH_SIZE.value] = tiny_batch_size
    dat_def[RunnerConst.SYNC_PER_N_BATCH.value] = num_tiny_batch
    return dat_def


def get_dataloader(ctx, mode):
    dat_def = get_datadef(ctx, mode)
    if dat_def is None:
        return None
    data_type = dataset_name_map(
        ctx, dat_def[RunnerConst.DATA_TYPE.value])
    if mode in ctx.args.share_memory_datasets:
        shared_data = ctx.args.share_memory_datasets[mode]
    else:
        shared_data = None
    if type(ctx.compose) is dict:
        dataset = get_subclass_by_name(
            DataSetBase, data_type)(
                data = shared_data, **dat_def)
    else:
        dataset = get_subclass_by_name(
            DataSetBase, data_type)(
                feature_defs = ctx.compose.feature_defs,
                data = shared_data, **dat_def)

    if not dist.is_initialized():

        sampler_type = "RandomSampler"
    else:
        sampler_type = "DistributedSampler"
    if RunnerConst.SAMPLER.value in dat_def:
        sampler_def = dat_def[RunnerConst.SAMPLER.value]
        sampler_def[RunnerConst.BATCH_SIZE.value] = \
            dat_def[RunnerConst.BATCH_SIZE.value]
        sampler_type = sampler_def[RunnerConst.TYPE.value]
    else:


        sampler_def = dict(shuffle = False)
    sampler = get_subclass_by_name(
        SamplerBase, sampler_type)(dataset, **sampler_def)

    return torch.utils.data.DataLoader(
        dataset, shuffle = False, sampler = sampler,
        persistent_workers = ctx.args.num_workers > 0,
        batch_size = None if sampler.is_batch_sampler else
        dat_def[RunnerConst.BATCH_SIZE.value],
        num_workers = ctx.args.num_workers, pin_memory = ctx.args.pin_memory)


def get_labels(ctx, samples, **kw):
    dataset = kw.get('dataset', None)
    if dataset is not None:
        label_groups = ctx.compose[dataset].get_labels(samples)
    else:
        label_groups = ctx.compose.get_labels(samples)
    return label_groups[RunnerConst.GROUP.value]


def ema_step(ctx, model, ema_model, **kw):

    for model_param, ema_model_param in zip(
        model.parameters(), ema_model.parameters()):

        param = model_param.data * ctx.ema_alpha + \
            ema_model_param * (1. - ctx.ema_alpha)
        ema_model_param.data.copy_(param)



