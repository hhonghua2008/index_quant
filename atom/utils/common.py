



import os
import re
import sys
import glob
import json
import time
import torch
import random
import socket

import numpy as np
import configparser as cp

from collections import namedtuple
from typing import Dict, List, Tuple
from atom.utils.error import InitError

ConstTuple = namedtuple("ConstTuple", ["name", "value"])
ConstValue = namedtuple("ConstValue", ["value"])


class Argument(dict):



    def __init__(self, *args, **kwargs):
        super(Argument, self).__init__(*args, **kwargs)

    def __getattr__(self, key):
        if key not in self:
            return None
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


def update_args(args):
    main_cfg = args.config.get("main")
    new_args = main_cfg.get("args", {})
    for k, v in new_args.items():
        if k in ['config', 'local_rank']:
            raise UserWarning(
                f"{k} is forbidden to set from config.yaml, skip it.")
        setattr(args, k, v)
    return args


def chown2myself(folder):
    pass






def get_subclass_by_name(cls, name, default = None):
    def _get_subclass_by_name(cls, name):
        sub_class_list = cls.__subclasses__()
        for clss in sub_class_list:
            if clss.__name__ == name:
                return clss
            clss = _get_subclass_by_name(clss, name)
            if clss is not None:
                return clss
        return None
    clss = _get_subclass_by_name(cls, name)
    if clss is None:
        if default is None:
            raise NotImplementedError(
                f"base:{cls.__name__}, sub-class-name:{name}")
        else:
            clss = default
    return clss


def get_mem_usage():
    import psutil
    mem_info = psutil.Process(os.getpid()).memory_info()
    return mem_info.rss


def find_all_files(folder, pattern):
    file_pattern = os.path.join(folder, pattern)
    return glob.glob(file_pattern)


def sizeof_fmt(num, suffix = 'B'):
    for unit in ['', 'ki', 'Mi', 'Gi', 'Ti', 'Pi', 'Ei', 'Zi']:
        if abs(num) < 1024.0:
            return f"{num:3.2f} {unit}{suffix}"
        num /= 1024.0
    return f"{num:.2f} Yi{suffix}"


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not args.cpu:
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)








def get_server_iplist(filename):
    """Read server IP list from a file.
    
    Args:
        filename: Path to the file containing IP addresses (one per line)
        
    Returns:
        List of IP addresses as strings
        
    Raises:
        IOError: If the file cannot be read
    """
    try:
        with open(filename, 'r') as fp:
            server_iplist = [line.rstrip() for line in fp]
    except IOError as e:
        msg = 'read ip list failed with path:%s, err_msg: %s' % (filename, e)
        raise IOError(msg) from e
    return server_iplist


def get_kspeedcredentials(target):
    origin = "~/.kspeedcredentials"
    username, password = None, None
    if not os.path.exists(target):
        msg = "[ERROR] please config your kspeed account first:\n" + \
                "\tkspeedcmd config --username {username} --password {password}\n" + \
                "\tcp {} {} \n".format(origin, target)
        raise RuntimeError(msg)
    c = cp.ConfigParser()
    c.read(target)
    sec = "KSpeedCredentials"
    username = c[sec]["username"]
    password = c[sec]["password"]
    return username, password


def set_required_params(cls, kwargs, required_params):
    """Set required parameters from kwargs to cls.
    
    Args:
        cls: Class instance to set parameters on
        kwargs: Dictionary of keyword arguments
        required_params: List of ConstTuple objects with name and value attributes
        
    Raises:
        ValueError: If a required parameter is missing from kwargs
    """
    for k in required_params:
        if k.name in kwargs:
            setattr(cls, k.name, kwargs[k.name])
        else:
            raise ValueError(f"{k.name} is required for {cls.__class__.__name__}")


def is_socket_usable(host, port):
    """Check if a socket connection can be established.
    
    Returns True if connection succeeds (socket is usable), False otherwise.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect((host, port))
        s.shutdown(2)
        return True
    except socket.error:
        return False
    finally:
        s.close()


def is_socket_usable_bind(host, port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, port))
            s.listen()
    except socket.error as e:
        return False
    return True


def is_host_up(host):
    return os.system(f"ping -c 1 {host}") == 0


def get_usable_port(host, try_cnt = 10, port_range=(5000, 65000)):
    for i in range(try_cnt):
        port = random.randint(*port_range)
        if is_socket_usable(host, port):
            return port
    raise InitError(f"get port failed with {try_cnt} tries")


def randint(start, end):

    span = end - start
    return (time.time_ns() * 214013) % span + start


def get_free_ports(n, try_cnt = 10, port_range = (6666, 29999)):
    ports = []
    for i in range(n * try_cnt):
        port = randint(*port_range)
        if port not in ports and is_socket_usable_bind('localhost', port):
            ports.append(port)
            if len(ports) == n:
                return ports
    raise InitError(f"get port failed with {try_cnt} tries")


def get_redis_cli(config = "config/redis_cluster.json"):
    """Get Redis cluster client.
    
    Args:
        config: Path to JSON config file containing Redis cluster configuration
        
    Returns:
        RedisCluster client instance
    """
    import rediscluster
    try:
        with open(config) as fp:
            redis_cluster = json.load(fp)
        return rediscluster.RedisCluster(
            startup_nodes = redis_cluster)
    except FileNotFoundError:
        raise FileNotFoundError(f"Redis config file not found: {config}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in Redis config file {config}: {e}")


def notices(messages):

    length = 72
    bound = "=" * length
    message_template = "={}="
    blank = message_template.format(" " * (length - 2))
    homepage = [bound, blank]
    for msg in messages:
        total_space = (length - 2 - len(msg))
        half_space = total_space // 2
        l_span = " " * half_space
        r_span = " " * (total_space - half_space)
        homepage.append(blank)
        homepage.append(
            message_template.format(f"{l_span}{msg}{r_span}"))
    homepage.append(blank)
    homepage.append(bound)
    homepage.append("\n")
    sys.stdout.write("\n".join(homepage))
    sys.stdout.flush()


def merge(intervals: List[List[int]]) -> List[List[int]]:

    merged = []
    intervals.sort()
    for interval in intervals:
        if not merged or merged[-1][-1] < interval[0]:
            merged.append(interval)
        else:
            merged[-1][-1] = max(merged[-1][-1], interval[-1])
    return merged














def get_cuda_usage():
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    return pynvml.nvmlDeviceGetMemoryInfo(handle).used/1024**2


def dynamic_import(paths, packages):
    import importlib
    for path in paths:
        sys.path.append(path)
    for package in packages:
        importlib.import_module(package)

