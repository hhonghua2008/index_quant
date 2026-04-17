import time
import argparse
import logging
import rama.runners
from rama.utils import get_subclass_by_name


class BlockLogFilter(logging.Filter):
    blocked_logs = [
        "Reducer buckets have been rebuilt in this iteration."
    ]
    def filter(self, record):
        return record.msg not in self.blocked_logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--runner", default = "BeamsearchRunner")
    parser.add_argument(
        "--cluster", default = "local", choices = ["local", "kubernetes", "torch", "slurm"]
    )

    parser.add_argument("--mode", default = "run")
    parser.add_argument("--log-level", default = "INFO")
    parser.add_argument("--local_rank", help = "only used for torch launch, do not specify")
    parser.add_argument('--log', default = './logs/rama_daily_h_ann.log')
    args = parser.parse_args()

    logger = logging.getLogger("torch.nn.parallel.distributed")
    logger.addFilter(BlockLogFilter())

    if args.cluster == "kubernetes":
        import os
        from rama.utils.distributed import is_host_up
        import torch.distributed as dist
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        nodename = os.environ["NODE_NAME"]
        logging.basicConfig(
            level = args.log_level,
            format = f"%(asctime)s\t{rank}\t%(levelname)s\t%(name)s\t%(message)s",
            filename = args.log,
            filemode = 'a'
        )
        logger.info(
            f"Worker info: nodename = {nodename}, rank = {rank}, world_size = {world_size}."
        )
        while True:
            master_addr = os.environ["MASTER_ADDR"]
            if is_host_up(master_addr):
                break
            time.sleep(10)
        dist.init_process_group(backend = "nccl", rank = rank, world_size = world_size)
        logger.debug("Connection successful.")
    elif args.cluster == "torch":
        import torch
        import torch.distributed as dist

        logging.basicConfig(
            level = args.log_level,
            format = f"%(asctime)s\t{args.local_rank}\t%(levelname)s\t%(message)s",
            filename = args.log,
            filemode = 'a'
        )
        torch.cuda.set_device(int(args.local_rank))
        dist.init_process_group(backend = "nccl", init_method = "env://")
        logger.debug("Connection successful.")
    else:
        logging.basicConfig(
            level = args.log_level, format = f"%(asctime)s\t%(levelname)s\t%(module)s\t%(lineno)d\t%(message)s",
            filename = args.log,
            filemode = 'a'
        )
    try:
        runner = get_subclass_by_name(rama.runners.BaseRunner, args.runner)(
            args.config
        )
        getattr(runner, args.mode)()
    except Exception as e:
        logger.exception(f"Runner failed with exception: {repr(e)}")
        raise e



