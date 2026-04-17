import os
import logging
import uuid
import torch
import torch.distributed as dist


def is_host_up(master_addr):
    return os.system(f"ping -c 1 {master_addr}") == 0


def is_distributed():
    return dist.is_initialized()


def dist_local_wrapper(dist_func, local_func):
    def dist_local_func(*args, **kwargs):
        if is_distributed():
            return dist_func(*args, **kwargs)
        else:
            return local_func(*args, **kwargs)

    return dist_local_func


def get_uuid():
    if is_distributed():
        rank = dist.get_rank()
        if rank == 0:
            uuid_container = [uuid.uuid4().hex]
        else:
            uuid_container = [None]
        dist.broadcast_object_list(uuid_container)
        return uuid_container[0]
    else:
        return uuid.uuid4().hdex


get_rank = dist_local_wrapper(dist.get_rank, lambda: 0)
get_world_size = dist_local_wrapper(dist.get_world_size, lambda: 1)
is_master = dist_local_wrapper(lambda: dist.get_rank() == 0, lambda: True)
barrier = dist_local_wrapper(dist.barrier, lambda: None)

broadcast = dist_local_wrapper(dist.broadcast, lambda *args, **kwargs: None)
broadcast_object_list = dist_local_wrapper(dist.broadcast_object_list, lambda *args, **kwargs: None)


def reduce(tensor, op = dist.ReduceOp.SUM):
    tensor = tensor.clone()
    if is_distributed():
        dist.reduce(tensor, 0, op = op)
        return tensor
    else:
        return tensor


def all_reduce(tensor, op = dist.ReduceOp.SUM):
    tensor = tensor.clone()
    if is_distributed():
        dist.all_reduce(tensor, op = op)
        return tensor
    else:
        return tensor


def all_gather(tensor):
    if is_distributed():
        tensor_list = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(tensor_list, tensor)
        return tensor_list
    else:
        return [tensor]


def gather(tensor):
    if is_distributed():
        if is_master():
            tensor_list = [
                    torch.zeros_like(tensor) for _ in range(dist.get_world_size())
                    ]
            dist.gather(tensor, tensor_list)
            return tensor_list
        else:
            dist.gather(tensor)
    else:
        return [tensor]


def gather_object(obj):
    if is_distributed():
        if is_master():
            obj_list = [None] * dist.get_world_size()
            dist.gather_object(obj, obj_list)
            return obj_list
        else:
            dist.gather_object(obj)
    else:
        return [obj]


def all_gather_object(obj):
    if is_distributed():
        obj_list = [None] * dist.get_world_size()
        dist.all_gather_object(obj, obj_list)
        return obj_list
    else:
        return [obj]


def broadcast_object(obj = None):
    if is_distributed():
        if is_master():
            obj_container = [obj]
        else:
            obj_container = [None]

        dist.broadcast_object_list(obj_container)
        return obj_container[0]
    else:
        return obj


def master_only_wrapper(func):
    def master_only_func(*args, **kwargs):
        if is_master():
            return func(*args, **kwargs)

    return master_only_func


def orderly_wrapper(func):
    def orderly_func(*args, **kwargs):
        if is_distributed():
            rank = get_rank()
            for i in range(get_world_size()):
                dist.barrier()
                if i == rank:
                    out = func(*args, **kwargs)
            dist.barrier()
            return out
        else:
            return func(*args, **kwargs)

    return orderly_func


master_warning = master_only_wrapper(logging.warning)
master_info = master_only_wrapper(logging.info)
master_debug = master_only_wrapper(logging.debug)

orderly_warning = orderly_wrapper(logging.warning)
orderly_info = orderly_wrapper(logging.info)
orderly_debug = orderly_wrapper(logging.debug)

warning = logging.warning
info = logging.info
debug = logging.debug
