



import os
import glob
import torch

from atom.runner.constants import RunnerConst
from atom.checkpoint import CheckPointBase
from atom.utils.atom_logger import get_logger
from torch.nn.parallel import DistributedDataParallel as DDP

from cryptography.fernet import Fernet
import io

from atom.transfer import get_model_transfer

def load_model(path, device, key):
    if key != None:
        fernet = Fernet(key)
        with open(path, 'rb') as f:
            return torch.load(io.BytesIO(fernet.decrypt(f.read())), device).state_dict()
    else:
        return torch.load(path, map_location = device).state_dict()

logger = get_logger()


class GeneralCheckPoint(CheckPointBase):


    def __init__(self, ctx):
        super(GeneralCheckPoint, self).__init__(ctx)
#        self.disable = ctx.args.disable_checkpoint
        self.disable = False
        main_config = ctx.config.get(RunnerConst.MAIN_CONFIG.value)
        self.checkpoint_mode = main_config.get(*RunnerConst.CHECKPOINT_MODE)
        self.max_epochs = ctx.config.get(RunnerConst.MAX_EPOCHS.value)
        self.transfer = get_model_transfer(ctx.config.get(RunnerConst.MODEL_TYPE.value), ctx.args.format)
        if hasattr(ctx.args, 'key'):
            self.key = ctx.args.key
        else:
            self.key = None

    def new_checkpoint_path(self, epoch, batch_idx, **kw):
        

        if self.checkpoint_mode == RunnerConst.CHECKPOINT_MODE_DORMANT.value:
#            logger.info(f'checkpoint_mode = {self.checkpoint_mode}')
            return []
        elif self.checkpoint_mode == RunnerConst.CHECKPOINT_MODE_LAST.value and epoch != self.max_epochs:
            logger.info(f'checkpoint_mode = {self.checkpoint_mode} and epoch != self.max_epochs')
            return []
        elif self.checkpoint_mode == RunnerConst.CHECKPOINT_MODE_NORMAL.value \
            or self.checkpoint_mode == RunnerConst.CHECKPOINT_MODE_LAST.value:
            return [os.path.join(
                self.checkpoint_dir,
                "{}_Epoch:{:04d}_Batch{:08d}.pth.tar".format(
                    self.model_name, epoch, batch_idx))]
        elif self.checkpoint_mode == RunnerConst.CHECKPOINT_MODE_LATEST.value:
            logger.info(f'checkpoint_mode = {self.checkpoint_mode}')
            return [os.path.join(
                self.checkpoint_dir,
                f"{self.model_name}_latest.pth.tar")]
        else:
            raise RuntimeError(f"Unsupported checkpoint mode: {self.checkpoint_mode}")

    def get_checkpoint_path(self):
        checkpoints = glob.glob(
            os.path.join(self.checkpoint_dir, f'{self.model_name}_Epoch*_Batch*.pth.tar'))
        if len(checkpoints) == 0:
            logger.info(f'checkpoints is empty: {checkpoints}')
            return None
        path = checkpoints[0]
        for i in range(1, len(checkpoints)):
            if checkpoints[i] > path:
                path = checkpoints[i]
        return path

    def build(self, epoch, batch_idx, model, **kw):


        checkpoint = {
            RunnerConst.EPOCH.value: epoch,
            RunnerConst.BATCH_IDX.value: batch_idx,
            RunnerConst.STATE_DICT.value: model.state_dict(),
            **{k:v.state_dict() for k, v in kw.items() if v is not None}}

        return checkpoint

    def save(self, epoch, batch_idx, model, **kw):
        if self.disable:
            logger.info(f'disable save.')
            return
        if not self.checkpoint_dir:
            logger.info(f'checkpoint_dir is None.')
            return
        if batch_idx > 0 and batch_idx % self.checkpoint_freq != 0:
            return
        batch_idx = abs(batch_idx)
        filename_list = self.new_checkpoint_path(epoch, batch_idx, **kw)
        if len(filename_list) == 0:
#            logger.info(f'filename_list is empty.')
            return
        checkpoint = self.build(epoch, batch_idx, model, **kw)
        if not self.is_the_select_device:
            del checkpoint
            logger.info(f'is_the_select_device is False.')
            return
        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)
        for idx, filename in enumerate(filename_list):
            if idx == 0:
                torch.save(checkpoint, filename)
                logger.info(f'save {filename}')
            else:
                os.system(f"cp {filename_list[0]} {filename}")
                logger.info(f'cp {filename_list[0]} to {filename}')
        del checkpoint


    def basic_load(self, model, path = RunnerConst.CHECKPOINT_DEFAULT.value):
        if path == RunnerConst.CHECKPOINT_DEFAULT.value:
            path = self.get_checkpoint_path()
        if path is None:
            logger.info(f"path is None")
            return {}, {}
        logger.info(f"loading checkpoint in:{path}")
        map_location = {
            f"{RunnerConst.CUDA.value}: {RunnerConst.DEFAULT_WORLD_RANK.value}":
            f"{RunnerConst.CUDA.value}: {self.device}"}

        if self.key != None:
            checkpoint = load_model(path, map_location, self.key)
            if model is not None:
                if isinstance(model, DDP):
                    model.module.load_state_dict(self.transfer.execute(checkpoint))
                else:
                    model.load_state_dict(self.transfer.execute(checkpoint))
            snapshot = dict()
        else:
            logger.info(f'torch load {path}')
            checkpoint = torch.load(path, map_location = map_location)
            for field in [RunnerConst.STATE_DICT.value, 'ema_model']:
                if field in checkpoint.keys() and checkpoint[field] != None:
                    checkpoint[field] = self.transfer.execute(checkpoint[field])
                    logger.info(f'transfered {field} and save in checkpoint.')
                else:
                    logger.info(f'{field} is not in checkpoint.')

            snapshot = dict(
                epch = checkpoint[RunnerConst.EPOCH.value],
                batch_idx = checkpoint.get(RunnerConst.BATCH_IDX.value, None))
            if model is not None:
                model.load_state_dict(checkpoint[RunnerConst.STATE_DICT.value])

        loaded_items = set([
            RunnerConst.EPOCH.value,
            RunnerConst.BATCH_IDX.value,
            RunnerConst.STATE_DICT.value])
        return snapshot, {k:v for k,v in checkpoint.items() if k not in loaded_items}

    def load(self, model, **kw):
        snapshot, checkpoint = self.basic_load(model)
        for item in checkpoint:
            if item not in kw or kw[item] is None:
                continue
            kw[item].load_state_dict(checkpoint[item])
        return snapshot

