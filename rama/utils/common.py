import re
import socket
import inspect
import copy


class CallableError:
    def __init__(self, error):
        self.error = error

    def __call__(self):
        raise self.error


def get_free_port():
    sock = socket.socket()
    sock.bind(('', 0))
    return sock.getsockname()[1]


def get_all_subclasses(cls):
    return list(
            set(cls.__subclasses__()).union(
                [s for c in cls.__subclasses__() for s in get_all_subclasses(c)]
                )
            )


def get_subclass_by_name(cls, name):
    cls_map = {c.__name__: c for c in [cls] + get_all_subclasses(cls)}
    if name not in cls_map:
        raise NotImplementedError(f"base: {cls.__name__}, sub-class: {name}")
    return cls_map[name]


def instantiate(base_cls, init_dict, default_cls = None, default_kwargs = None):
    default_cls = base_cls if default_cls is None else default_cls
    kwargs = {} if default_kwargs is None else copy.deepcopy(default_kwargs)
    if isinstance(init_dict, str):
        init_dict = {"type": init_dict}

    init_dict = copy.deepcopy(init_dict)
    cls = get_subclass_by_name(base_cls, init_dict.pop("type", default_cls.__name__))
    init_dict.update(init_dict.pop("kwargs", {}))
    kwargs.update(init_dict)
    return cls(**kwargs)


def snake_to_camel(name):
    return "".join(word.capitalize() for word in name.split("_"))

def camel_to_snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def join_if_not_empty(sep, str_list):
    return sep.join(filter(None, str_list))


def get_tradedays(start = None, end = None, *, backdays = None, tradedays_path = None):
    tradedays  = [int(i[:-1]) for i in open(tradedays_path, "r")]
    if start is None:
        start = 0
    if end is None:
        end = 999999
    result = [day for day in tradedays if int(start) <= day <= int(end)]
    if backdays is not None:
        start_di = tradedays.index(result[0])
        result = tradedays[start_di - backdays : start_di] + result
    return result


def all_init_parameters(cls):
    params = {}
    for c in reversed(inspect.getmro(cls)):
        params.update(init_parameters(c))
    return params


def init_parameters(cls):
    params = inspect.signature(cls.__init__).parameters
    return {
        k: v
        for k, v in params.items()
        if k != "self"
        and v.kind
        not in [inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL]
        }


def get_device(device: str = None, verbose: bool = True, prefer_cpu_for_small_tensors: bool = False) -> str:
    """
    获取计算设备，支持自动检测 MPS (MacBook M2 GPU)
    
    Args:
        device: 设备字符串，可选值：
            - 'cpu': CPU
            - 'cuda': CUDA GPU
            - 'mps': Apple Silicon GPU (MPS)
            - 'auto': 自动检测（优先使用 MPS，然后是 CUDA，最后是 CPU）
            - None: 等同于 'auto'
        verbose: 是否输出设备信息日志
        prefer_cpu_for_small_tensors: 如果为 True，对于小张量优先使用 CPU
    
    Returns:
        设备字符串
    """
    try:
        import torch
    except ImportError:
        # 如果 torch 未安装，返回 cpu 或用户指定的设备
        if verbose:
            print("[Device] PyTorch not installed, using CPU")
        if device is None or device == 'auto':
            return 'cpu'
        return device
    
    original_device = device
    
    # 检查 macOS 版本（某些操作需要 macOS 13+）
    import platform
    macos_version = None
    if platform.system() == 'Darwin':
        try:
            macos_version_str = platform.mac_ver()[0]
            macos_version = tuple(map(int, macos_version_str.split('.')))
        except:
            pass
    
    if device is None or device == 'auto':
        # 自动检测：优先使用 MPS（MacBook M2），然后是 CUDA，最后是 CPU
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            # 如果 macOS 版本较低（< 13.0），很多操作不支持 MPS，可能性能更差
            if macos_version and macos_version < (13, 0):
                if verbose:
                    print("[Device] Warning: macOS version < 13.0, many operations don't support MPS")
                    print("[Device] Consider using CPU for better performance, or upgrade to macOS 13+")
                # 仍然使用 MPS，但给出警告
            selected_device = 'mps'
        elif torch.cuda.is_available():
            selected_device = 'cuda'
        else:
            selected_device = 'cpu'
    elif device == 'mps':
        # 检查 MPS 是否可用
        if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            import warnings
            warnings.warn(
                "MPS (Metal Performance Shaders) is not available. "
                "Falling back to CPU. Make sure you're running on macOS with Apple Silicon.",
                UserWarning
            )
            selected_device = 'cpu'
        else:
            selected_device = 'mps'
    else:
        # 直接返回指定的设备（cpu, cuda 等）
        selected_device = device
    
    # 输出设备信息
    if verbose:
        device_info = []
        device_info.append(f"[Device] Requested: {original_device if original_device else 'auto'}")
        device_info.append(f"[Device] Selected: {selected_device}")
        
        # 检查各设备可用性
        mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        cuda_available = torch.cuda.is_available()
        device_info.append(f"[Device] MPS available: {mps_available}")
        device_info.append(f"[Device] CUDA available: {cuda_available}")
        
        if macos_version:
            device_info.append(f"[Device] macOS version: {'.'.join(map(str, macos_version))}")
            if macos_version < (13, 0) and selected_device == 'mps':
                device_info.append("[Device] ⚠ macOS < 13.0: Many operations will fall back to CPU")
                device_info.append("[Device] ⚠ Consider using CPU if performance is slower")
        
        if selected_device == 'mps':
            device_info.append("[Device] ✓ Using Mac GPU (MPS) for computation")
        elif selected_device == 'cuda':
            device_info.append("[Device] ✓ Using CUDA GPU for computation")
        else:
            device_info.append("[Device] ⚠ Using CPU for computation")
        
        print("\n".join(device_info))
    
    return selected_device


def check_tensor_device(tensor, name: str = "Tensor"):
    """
    检查张量所在的设备并输出信息
    
    Args:
        tensor: PyTorch 张量
        name: 张量名称（用于日志输出）
    """
    if hasattr(tensor, 'device'):
        device_str = str(tensor.device)
        if 'mps' in device_str:
            print(f"[{name}] Device: {device_str} ✓ (Mac GPU)")
        elif 'cuda' in device_str:
            print(f"[{name}] Device: {device_str} ✓ (CUDA GPU)")
        else:
            print(f"[{name}] Device: {device_str} (CPU)")
        return device_str
    else:
        print(f"[{name}] Not a tensor or device info not available")
        return None

