#!/usr/bin/env python
# -*- coding: utf-8 -*-

# PyTorch 2.4+ on Windows: disable libuv (not in Windows build)
import os
if "USE_LIBUV" not in os.environ:
    os.environ["USE_LIBUV"] = "0"

import sys
import time
import json
import requests
import argparse
import random
import torch.multiprocessing as mp
import numpy as np

from atom.compile.compiler import Compiler
from atom.cluster.environ import EnvironBase

from atom.runner.base import RunnerBase
from atom.runner.constants import MainConst
from atom.runner.constants import RunnerConst

from atom.utils.common import set_seed
from atom.utils.common import ConstValue
from atom.utils.common import update_args
from atom.utils.common import chown2myself
from atom.utils.common import get_subclass_by_name
from atom.utils.data import load_data_in_once

sys.path.insert(0, ".")
from pearson.meta.meta import DailyUniv
from atom.utils.metadata import MetadataManager, load_metadata_from_npy


def extract_experiment_id_from_config(config_path):
    """Extract experiment ID from config file path.
    
    Args:
        config_path: Path to config file (e.g., 'yamls/atom/daily_h_new.yaml')
        
    Returns:
        Experiment ID extracted from filename without extension (e.g., 'daily_h_new')
    """
    if isinstance(config_path, str):
        # Get basename and remove extension
        basename = os.path.basename(config_path)
        name_without_ext = os.path.splitext(basename)[0]
        return name_without_ext
    return None


def setup_local_environment(args):
    """Automatically setup environment variables for Local cluster mode.
    
    This function sets up default environment variables if they are not already set,
    making it easier to run atom in Local mode without manual environment setup.
    """
    if args.cluster == MainConst.LOCAL.value:
        # Set default values only if not already set
        if 'gpus' not in os.environ:
            os.environ['gpus'] = str(args.device_map.split(',')[0] if args.device_map else '0')
        if 'RANK' not in os.environ:
            os.environ['RANK'] = '0'
        if 'WORLD_SIZE' not in os.environ:
            os.environ['WORLD_SIZE'] = '1'
        if 'MASTER_PORT' not in os.environ and args.master_port:
            os.environ['MASTER_PORT'] = str(args.master_port)
        elif 'MASTER_PORT' not in os.environ:
            # Generate random port if not specified
            master_port = random.randint(5000, 65000)
            os.environ['MASTER_PORT'] = str(master_port)
            args.master_port = master_port
        if 'MASTER_ADDR' not in os.environ:
            os.environ['MASTER_ADDR'] = 'localhost'
        if 'CUDA_VISIBLE_DEVICES' not in os.environ and args.device_map:
            os.environ['CUDA_VISIBLE_DEVICES'] = args.device_map
        elif 'CUDA_VISIBLE_DEVICES' not in os.environ:
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'


class SophonClient:
    '''sophon client for 'user'''

    def __init__(self, url):
        self.url = url

    def update(self, id, content):
        headers = {'Content-Type': 'application/json'}
        data = json.dumps({'id':id, 'content':json.dumps(content)})
        resp = requests.put(
                url = self.url, headers = headers, data = data)
        return resp


def sophon_update(runner, sophoncli, id, content, retry_times = 3, interval = 1):
    for retry in range(retry_times):
        try:
            resp = sophoncli.update(id, content)
            if resp.ok:
                runner.logger.info(f'update {content} succeeded!')
                break
            else:
                runner.logger.error(f'update {content} failed with '
                        f'{resp}, and retry({retry})')
        except Exception as e:
            runner.logger.exception(f'update {content} failed with exception, '
                    f'and retry({retry})')
            if retry == retry_times - 1:
                raise e 
        time.sleep(interval)


def transform(args):
    result_folder = args.pred_save_path[:-4]
    model_name = args.experiment_id

    y_pred = []
    import pandas as pd
    import glob
    for result_file in glob.glob(f'{result_folder}/y_pred*'):
        try:
            piece_of_result = pd.read_parquet(result_file).values
        except Exception as e:
            print(f"read Parquet file {result_file} error: {e}")
            piece_of_result = None
            continue
        y_pred.append(piece_of_result)
    
    y_pred = np.concatenate(y_pred)

    dir_path = os.path.dirname(result_folder)

    if args.local_rank == 0:
#        np.save(args.pred_save_path, y_pred)
#        chown2myself(args.pred_save_path)

        # 使用统一的元数据管理器来获取日期和股票信息
        metadata_manager = None
        
        # 尝试从 atom config 中的数据路径加载元数据
        try:
            predict_config = args.config.data['data']['predict']
            subdataset_list = predict_config.get('subdataset_list', [])
            
            # 查找特征或标签的数据路径
            data_path = None
            for subdataset in subdataset_list:
                for name, subconfig in subdataset.items():
                    if 'data_path' in subconfig:
                        data_path = subconfig['data_path']
                        # 检查是否有对应的 .npy 文件
                        if os.path.isdir(data_path):
                            # 查找 .npy 文件
                            import glob
                            npy_files = glob.glob(os.path.join(data_path, '*.npy'))
                            if npy_files:
                                data_path = npy_files[0]
                                break
                        elif os.path.isfile(data_path):
                            break
                if data_path:
                    break
            
            # 尝试从数据路径加载元数据
            if data_path:
                print(f"Trying to load metadata from data path: {data_path}")
                metadata_manager = load_metadata_from_npy(data_path)
        except Exception as e:
            print(f"Failed to load metadata from atom config: {e}")
        
        # 如果无法从数据路径加载，尝试从 rama 配置加载
        if metadata_manager is None:
            import yaml
            from pathlib import Path
            project_root = Path(__file__).parent.absolute()
            possible_config_paths = [
                os.path.join(project_root, "yamls", "rama", "dump_daily_h_new.yaml"),
                os.path.join(project_root, "yamls", "rama", "dump_label.yaml"),
            ]
            for config_path in possible_config_paths:
                if os.path.exists(config_path):
                    try:
                        print(f"Trying to load metadata from rama config: {config_path}")
                        metadata_manager = MetadataManager(rama_config_path=config_path)
                        print(f"Successfully loaded metadata from {config_path}")
                        break
                    except Exception as e:
                        print(f"Failed to load metadata from {config_path}: {e}")
                        continue
        
        # 如果仍然无法加载元数据，使用 fallback 方法
        if metadata_manager is None:
            print("  ⚠️  Cannot load metadata, using fallback method (may cause incorrect date mapping)")
            if args.upath:
                univ = DailyUniv(args.upath, start_date=None, end_date=None)
            else:
                raise ValueError("Cannot determine metadata and upath is not provided")
        else:
            # metadata_manager 可能没有 univ（如果从 metadata.json 加载了完整信息）
            if metadata_manager.univ is not None:
                univ = metadata_manager.univ
                print(f"  Using metadata manager (with DailyUniv), dates range: {univ.dates[0] if len(univ.dates) > 0 else 'N/A'} to {univ.dates[-1] if len(univ.dates) > 0 else 'N/A'} ({len(univ.dates)} days)")
            else:
                # 从 metadata.json 加载，不需要 univ
                dates = metadata_manager.dates
                print(f"  Using metadata manager (from metadata.json), dates range: {dates[0] if len(dates) > 0 else 'N/A'} to {dates[-1] if len(dates) > 0 else 'N/A'} ({len(dates)} days)")
                univ = None  # 标记不需要 univ
        
        # 获取预测的索引范围（支持日期或索引配置）
        predict_config = args.config.data['data']['predict']
        start_date = predict_config.get('start_date')
        end_date = predict_config.get('end_date')
        
        if start_date is not None or end_date is not None:
            # 使用日期配置
            if metadata_manager is None:
                # 如果还没有 metadata_manager，尝试创建
                try:
                    from atom.utils.metadata import convert_date_to_indices
                    # 尝试从数据路径加载（load_metadata_from_npy 已在文件顶部导入）
                    subdataset_list = predict_config.get('subdataset_list', [])
                    data_path = None
                    for subdataset in subdataset_list:
                        for name, subconfig in subdataset.items():
                            if 'data_path' in subconfig:
                                data_path = subconfig['data_path']
                                if os.path.isdir(data_path):
                                    import glob
                                    npy_files = glob.glob(os.path.join(data_path, '*.npy'))
                                    if npy_files:
                                        data_path = npy_files[0]
                                        break
                                break
                        if data_path:
                            break
                    
                    if data_path:
                        metadata_manager = load_metadata_from_npy(data_path)
                    
                    if metadata_manager:
                        start_idx, end_idx = metadata_manager.get_date_indices(
                            start_date if start_date else metadata_manager.metadata.get('data_file_date_range', {}).get('start_date', 0),
                            end_date if end_date else metadata_manager.metadata.get('data_file_date_range', {}).get('end_date')
                        )
                    elif univ:
                        # 如果无法加载元数据，使用 univ 计算
                        if start_date:
                            start_idx = univ.find_first_no_smaller_than(univ.dates, start_date)
                        else:
                            start_idx = 0
                        if end_date:
                            end_idx = univ.find_last_no_smaller_than(univ.dates, end_date) + 1
                        else:
                            end_idx = len(univ.dates)
                    else:
                        raise ValueError("Cannot convert dates to indices: both metadata_manager and univ are None")
                except Exception as e:
                    print(f"Failed to convert dates to indices: {e}, using index configuration")
                    if univ:
                        default_end_idx = len(univ.dates)
                    elif metadata_manager:
                        default_end_idx = len(metadata_manager.dates) if metadata_manager.dates is not None else None
                    else:
                        default_end_idx = None
                    start_idx = predict_config.get('start_idx', 0)
                    end_idx = predict_config.get('end_idx', default_end_idx)
            else:
                # 使用 metadata_manager 计算索引
                start_idx, end_idx = metadata_manager.get_date_indices(
                    start_date if start_date else metadata_manager.metadata.get('data_file_date_range', {}).get('start_date', 0),
                    end_date if end_date else metadata_manager.metadata.get('data_file_date_range', {}).get('end_date')
                )
        else:
            # 向后兼容：使用索引配置
            start_idx = predict_config.get('start_idx', 0)
            end_idx = predict_config.get('end_idx', None)
            if end_idx is None:
                if univ:
                    end_idx = len(univ.dates)
                elif metadata_manager and metadata_manager.dates is not None:
                    end_idx = len(metadata_manager.dates)
                else:
                    raise ValueError("Cannot determine end_idx: need either univ or metadata_manager")

        # 使用 start_idx 和 end_idx 切片日期
        # 这些索引对应于预测中的数据索引（相对于数据文件日期范围）
        if metadata_manager:
            dates = metadata_manager.get_dates(start_idx, end_idx)
            tickers = metadata_manager.get_tickers()
        elif univ:
            dates = univ.dates[start_idx:end_idx]
            tickers = univ.tickers
        else:
            raise ValueError("Cannot determine dates and tickers: both metadata_manager and univ are None")

        data = y_pred.reshape(-1, len(tickers))
        
        # 对齐 dates 与预测行数：valid mask 过滤后可能使预测行数少于完整日期范围
        if len(dates) != data.shape[0]:
            print(f"  ⚠️  Dates count ({len(dates)}) != prediction rows ({data.shape[0]}), "
                  f"truncating dates to match valid samples (valid mask may have filtered days)")
            dates = dates[:data.shape[0]]
        
        print(f'data shape = {data.shape}, start_idx = {start_idx}, end_idx = {end_idx}')
        print(f' dates = {dates}')
        # 打印完整的日期范围（用于调试）
        if univ:
            print(f' univ.dates = {univ.dates}')
        elif metadata_manager and metadata_manager.dates is not None:
            print(f' metadata_manager.dates (full range) = {metadata_manager.dates}')
        df = pd.DataFrame(data, index = dates, columns = tickers)
        
        signal_path = os.path.join(dir_path, f'{model_name}.csv')
        df.to_csv(signal_path, index = True)
        
        print(f'saved to {signal_path}')
        return 


def main(local_rank, env, args):
    start_t = time.time()
    
    set_seed(args)
    
    args.local_rank = local_rank

    runner = get_subclass_by_name(
            RunnerBase, f'{args.runner}Runner')(
                    local_rank, env, args)

    sophoncli = None
    if args.automl and runner.is_the_select_device:
        sophoncli = SophonClient(args.automl)
        sophon_update(
                runner, sophoncli, args.experiment_id,
                {MainConst.STATUS.value:MainConst.RUNNING.value})
    try:
        if args.mode == 'predict':
            result_folder = args.pred_save_path[:-4]
            import glob
            for file in glob.glob(f'{result_folder}/y_pred*'):
                try:
                    os.remove(file)
                except Exception as e:
                    runner.logger.warning(f"Failed to remove {file}: {e}")

        result = runner.run(args.mode)

        if args.mode == 'predict':
            transform(args)
        if sophoncli:
            if result:
                content = {
                        MainConst.METRIC.value:float(
                            result[MainConst.BEST_METRIC.value]),
                        MainConst.STATUS.value:MainConst.SUCCEEDED.value}
            else:
                content = {MainConst.STATUS.value:MainConst.FAILED.value}
                runner.logger.info("this trial go nothing return")
            sophon_update(runner, sophoncli, args.experiment_id, content)
        if runner.is_the_select_device:
            chown2myself(runner.output_dir)
    except Exception as e:
        if sophoncli:
            sophon_update(runner, sophoncli, args.experiment_id,
                    {MainConst.STATUS.value:MainConst.FAILED.value})
        if runner.is_the_select_device:
            chown2myself(runner.output_dir)
        runner.logger.exception(f"atom.main exited with :{e}")
        raise e
        exit(-1)
    finished_t = time.time()
    runner.logger.info(f"job const: {finished_t - start_t}s")


def create_base_parser():
    """Create base argument parser with common arguments."""
    parser = argparse.ArgumentParser(add_help=False)
    
    # Common arguments
    parser.add_argument('-c', '--config', required=True,
                        help='Path to YAML configuration file')
    parser.add_argument('--experiment-id', type=str, default=None,
                        help='Experiment identifier (default: extracted from config filename without extension)')
    parser.add_argument('--runner', type=str, default='General',
                        help='Runner type: TS, Simple, General, etc. (default: General)')
    parser.add_argument('--cluster', type=str, default=MainConst.LOCAL.value,
                        choices=[MainConst.LOCAL.value, MainConst.KUBERNETES.value, MainConst.SLURM.value],
                        help=f'Cluster type (default: {MainConst.LOCAL.value})')
    parser.add_argument('--local_rank', type=int, default=None,
                        help='Local rank for distributed training (auto-set for Local cluster)')
    parser.add_argument('--device-map', type=str, default=None,
                        help='Device map (e.g., "0,1" for CUDA_VISIBLE_DEVICES)')
    parser.add_argument('--master-port', type=int, default=None,
                        help='Master port for distributed training (auto-generated if not specified)')
    parser.add_argument('--seed', type=int, default=10086,
                        help='Random seed (default: 10086)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU instead of GPU')
    parser.add_argument('--amp', action='store_true',
                        help='Enable automatic mixed precision')
    parser.add_argument('--share-memory', action='store_true',
                        help='Share memory for datasets')
    parser.add_argument('--tensorboard', action='store_true',
                        help='Enable TensorBoard logging')
    parser.add_argument('--time-trace', action='store_true',
                        help='Trace time consumption of each stage')
    parser.add_argument('--profile-trace', action='store_true',
                        help='Trace performance with torch.profile')
    parser.add_argument('-j', '--num-workers', type=int, default=0,
                        help='Number of data loading workers (default: 0)')
    parser.add_argument('--parallel', type=str, default='ddp',
                        choices=['ddp', 'fsdp', 'pipe'],
                        help='Parallelism strategy: ddp, fsdp, pipe (default: ddp)')
    
    return parser


def add_train_args(parser):
    """Add training-specific arguments."""
    parser.add_argument('--mode', type=str, default='train',
                        help='Mode: train, eval, test (default: train)')
    parser.add_argument('--close-find-unused-parameters', action='store_true',
                        help='Disable find_unused_parameters (speeds up training)')
    parser.add_argument('--disable-checkpoing', action='store_true',
                        help='Disable checkpoint saving during training')
    parser.add_argument('--close-pin-memory', action='store_true',
                        help='Disable pin memory feature')
    parser.add_argument('--oversold', type=int, default=1,
                        help='Oversold factor for GPU allocation (default: 1)')
    parser.add_argument('--automl', type=str, default=None,
                        help='AutoML service URL')
    return parser


def add_predict_args(parser):
    """Add prediction-specific arguments."""
    parser.add_argument('--mode', type=str, default='predict',
                        help='Mode (default: predict)')
    parser.add_argument('--pred-save-path', type=str, required=False, default=None,
                        help='Path to save prediction results (.npy file). If not specified, will be derived from export_result_dir in yaml config')
    parser.add_argument('--start_date', type=int, default=0,
                        help='Start date index')
    parser.add_argument('--end_date', type=int, default=1,
                        help='End date index')
    parser.add_argument('--upath', type=str, default=None,
                        help='Path to universe data')
    # Add automl argument for predict mode (used in main function)
    parser.add_argument('--automl', type=str, default=None,
                        help='AutoML service URL')
    return parser


def add_eval_args(parser):
    """Add evaluation-specific arguments."""
    parser.add_argument('--mode', type=str, default='eval',
                        help='Mode (default: eval)')
    # Add automl argument for eval mode (used in main function)
    parser.add_argument('--automl', type=str, default=None,
                        help='AutoML service URL')
    return parser


def add_export_args(parser):
    """Add export-specific arguments."""
    parser.add_argument('--mode', type=str, default='export',
                        help='Mode (default: export)')
    parser.add_argument('--format', type=str, default=None,
                        choices=['pt', 'onnx', 'script', 'apollo', 'tensorboard'],
                        help='Export format: pt, onnx, script, apollo, tensorboard (required for export mode)')
    parser.add_argument('--export-path', type=str, default='output/models',
                        help='Path to save exported model (default: output/models)')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to data for export (currently only export mode supported)')
    # Add automl argument for export mode (used in main function)
    parser.add_argument('--automl', type=str, default=None,
                        help='AutoML service URL')
    return parser


def setup_args_for_mode(args, mode):
    """Setup and validate arguments for specific mode."""
    # Set mode
    args.mode = mode
    
    # Set pin_memory (default to True if not explicitly disabled)
    if not hasattr(args, 'close_pin_memory'):
        args.close_pin_memory = False
    args.pin_memory = not args.close_pin_memory
    
    # Set close_find_unused_parameters (default to False if not explicitly set)
    # This is needed for distribute() function which is called in eval/predict modes
    if not hasattr(args, 'close_find_unused_parameters'):
        args.close_find_unused_parameters = False
    
    # Set launch_mode for Local cluster
    if not hasattr(args, 'launch_mode'):
        args.launch_mode = False
    
    # Ensure format attribute exists (default to None for non-export modes)
    if not hasattr(args, 'format'):
        args.format = None
    
    # Auto-setup Local mode environment
    if args.cluster == MainConst.LOCAL.value:
        setup_local_environment(args)
        if args.local_rank is None:
            args.local_rank = 0
        args.launch_mode = True
        args._env_setup_done = True  # Mark that env setup is done
    
    # Validate mode-specific requirements (before compiling config)
    if args.mode == RunnerConst.EXPORT.value:
        if not args.format:
            export_types = RunnerConst.EXPORT_TYPES.value
            if isinstance(export_types, list):
                export_types_str = ', '.join(export_types)
            else:
                export_types_str = str(export_types)
            raise ValueError(f"Please specify export format with --format. "
                           f"Options: {export_types_str}")
    
    # Note: Config compilation is done in run_with_args to avoid duplicate compilation
    
    return args


def run_with_args(args):
    """Run atom with parsed arguments (traditional mode or CLI subcommand mode)."""
    # Set pin_memory
    if not hasattr(args, 'close_pin_memory'):
        args.close_pin_memory = False
    args.pin_memory = not args.close_pin_memory
    
    # Set close_find_unused_parameters (default to False if not explicitly set)
    # This is needed for distribute() function which is called in eval/predict modes
    if not hasattr(args, 'close_find_unused_parameters'):
        args.close_find_unused_parameters = False
    
    # Set launch_mode default
    if not hasattr(args, 'launch_mode'):
        args.launch_mode = False

    # Ensure format attribute exists (default to None for non-export modes)
    if not hasattr(args, 'format'):
        args.format = None

    # Auto-setup Local mode environment variables (if not already done in setup_args_for_mode)
    if args.cluster == MainConst.LOCAL.value:
        if not hasattr(args, '_env_setup_done'):
            setup_local_environment(args)
            # Set default local_rank if not specified
            if args.local_rank is None:
                args.local_rank = 0
            # Set default launch_mode for Local cluster
            if not args.launch_mode:
                args.launch_mode = True

    if args.mode == RunnerConst.EXPORT.value:
        if not args.format:
            export_types = RunnerConst.EXPORT_TYPES.value
            if isinstance(export_types, list):
                export_types_str = ', '.join(export_types)
            else:
                export_types_str = str(export_types)
            raise ValueError(f"Please specify export format with --format. "
                           f"Options: {export_types_str}")

    # Compile config only if it's still a string (not already compiled)
    if isinstance(args.config, str):
        args.config = Compiler(args.config).compile()
    args = update_args(args)
    
    # Auto-derive pred_save_path and upath from config if not specified (for predict mode)
    if args.mode == 'predict':
        # Auto-derive pred_save_path from export_result_dir
        if not args.pred_save_path:
            try:
                # Access config data directly (same way as transform function does)
                export_result_dir = args.config.data.get("data", {}).get("predict", {}).get("export_result_dir")
                if export_result_dir:
                    # Use export_result_dir + .npy as pred_save_path
                    # transform function will remove .npy suffix to get the folder
                    # This ensures result_folder matches export_result_dir
                    # 跨平台：rstrip 同时处理 '/' 和 '\\'
                    args.pred_save_path = export_result_dir.rstrip('/\\') + ".npy"
                else:
                    raise ValueError("--pred-save-path is required when export_result_dir is not specified in yaml config")
            except Exception as e:
                raise ValueError(f"Failed to auto-derive pred_save_path from export_result_dir: {e}. "
                               f"Please specify --pred-save-path explicitly.")
        
        # Auto-derive upath from data_path if not specified
        if not args.upath:
            try:
                # Try to get upath from config (some configs might have it)
                predict_config = args.config.data.get("data", {}).get("predict", {})
                upath = predict_config.get("upath")
                
                # If not in config, try to derive from data_path
                if not upath:
                    subdataset_list = predict_config.get("subdataset_list", [])
                    if subdataset_list:
                        # Get first subdataset's data_path
                        # subdataset_list format: [{"label": {"data_path": ...}}, ...]
                        first_subdataset = subdataset_list[0]
                        if isinstance(first_subdataset, dict):
                            # Find data_path in nested structure
                            data_path = None
                            for key, value in first_subdataset.items():
                                if isinstance(value, dict) and "data_path" in value:
                                    data_path = value["data_path"]
                                    break
                            
                            if data_path:
                                # Try to derive upath from data_path
                                # Common pattern: .../run_dir/offline/features/... -> .../run_dir/offline/usim/
                                # 跨平台：统一用 '/' 做字符串匹配（Windows 路径也支持 '/'）
                                normalized = data_path.replace('\\', '/')
                                if "/run_dir/offline/" in normalized:
                                    # Extract base path before /run_dir/offline/
                                    base_path = normalized.split("/run_dir/offline/")[0]
                                    upath = os.path.join(base_path, "run_dir", "offline", "usim")
                                    # 使用 Path.as_posix 保证 upath 格式一致（pearson 等模块期望）
                                    from pathlib import Path
                                    upath = str(Path(upath).as_posix()).rstrip('/') + '/'
                
                if upath:
                    args.upath = upath
                else:
                    raise ValueError("Could not auto-derive upath from config")
            except Exception as e:
                raise ValueError(f"Failed to auto-derive upath from config: {e}. "
                               f"Please specify --upath explicitly. "
                               f"Example: --upath=./run_dir/offline/usim/")

    args.share_memory_datasets = load_data_in_once(
            args.config.get("data")) if args.share_memory else {}

    env = get_subclass_by_name(EnvironBase, args.cluster)(
            launch_mode = args.launch_mode, oversold = getattr(args, 'oversold', 1),
            device_map = args.device_map, master_port = args.master_port)
    
    if args.cluster == MainConst.KUBERNETES.value:
        if args.launch_mode or args.mode == RunnerConst.EXPORT.value:
            main(args.local_rank, env, args)
        elif env.ngpus_per_node == 1:
            main(0, env, args)
        else:
            mp.spawn(main, nprocs = env.ngpus_per_node, args = (env, args))
    elif args.cluster == MainConst.SLURM.value:
        local_rank = int(os.environ[MainConst.SLURM_LOCALID.value])
        main(local_rank, env, args)
    elif args.cluster == MainConst.LOCAL.value:
        # local_rank should already be set by setup_local_environment
        if args.local_rank is None:
            args.local_rank = 0
        main(args.local_rank, env, args)
    else:
        raise ValueError(f'unknown cluster name: {args.cluster}')


if __name__ == '__main__':
    # Check if first argument is a subcommand (train/predict/eval/export)
    # If yes, use CLI mode; otherwise use traditional mode for backward compatibility
    if len(sys.argv) > 1 and sys.argv[1] in ['train', 'predict', 'eval', 'export']:
        # CLI mode with subcommands
        parser = argparse.ArgumentParser(
            description='Atom - Unified interface for training and inference',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Train a model (experiment-id auto-extracted from config filename)
  python main_atom.py train -c yamls/atom/daily_h_new.yaml
  
  # Run prediction (experiment-id auto-extracted from config filename)
  python main_atom.py predict -c yamls/atom/h_pred.yaml \\
      --pred-save-path=output/predictions/h_pred.npy
  
  # Evaluate a model
  python main_atom.py eval -c yamls/atom/h_test.yaml
  
  # Export a model
  python main_atom.py export -c yamls/atom/h_test.yaml --format=onnx
            """
        )
        
        subparsers = parser.add_subparsers(dest='command', help='Command to execute')
        
        # Train command
        train_parser = subparsers.add_parser('train', help='Train a model',
                                             parents=[create_base_parser()])
        add_train_args(train_parser)
        
        # Predict command
        predict_parser = subparsers.add_parser('predict', help='Run prediction/inference',
                                               parents=[create_base_parser()])
        add_predict_args(predict_parser)
        
        # Eval command
        eval_parser = subparsers.add_parser('eval', help='Evaluate a model',
                                            parents=[create_base_parser()])
        add_eval_args(eval_parser)
        
        # Export command
        export_parser = subparsers.add_parser('export', help='Export a model',
                                              parents=[create_base_parser()])
        add_export_args(export_parser)
        
        args = parser.parse_args()
        
        if not args.command:
            parser.print_help()
            sys.exit(1)
        
        # Auto-set experiment-id from config filename if not specified
        if not args.experiment_id and args.config:
            args.experiment_id = extract_experiment_id_from_config(args.config)
        
        try:
            # Setup args for the specific mode
            args = setup_args_for_mode(args, args.command)
            run_with_args(args)
        except KeyboardInterrupt:
            print("\nInterrupted by user")
            sys.exit(130)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            if args.debug:
                import traceback
                traceback.print_exc()
            sys.exit(1)
    else:
        # Traditional mode (backward compatible)
        parser = argparse.ArgumentParser()
        parser.add_argument('--close-find-unused-parameters', action = 'store_true',
                help = 'find_unused_parameters will show down the training process'
                'default should be false, but for nas convinience default of this'
                'option is set to false')
        parser.add_argument('--disable-checkpoing', action = 'store_true',
                help = 'not checkpoing will be saved during trainging')
        parser.add_argument('--close-pin-memory', action = 'store_true',
                help = 'close pin-memory feature')
        parser.add_argument('--profile-trace', action='store_true',
                help = 'trace the performance with torch.profile')
        parser.add_argument('--experiment-id', type = str, default = None)
        parser.add_argument('--share-memory', action = 'store_true')
        parser.add_argument('--tensorboard', action = 'store_true')
        parser.add_argument('--export-path', type = str, default = 'output/models')
        parser.add_argument('--launch-mode', action = 'store_true')
        parser.add_argument('--time-trace', action = 'store_true',
                help = 'trace the tiem consumption of each stage')
        parser.add_argument('--parallel', type = str, default = 'ddp',
                help = 'which stage of parallism to use: ddp, fsdp, pipe; default: ddp')
        parser.add_argument('--local_rank', type = int)
        parser.add_argument('--device-map', help = 'just like CUDA_VISIBLE_DEVICES')
        parser.add_argument('--oversold', type = int, default = 1)
        parser.add_argument('--cluster', type = str, default = MainConst.KUBERNETES.value)
        parser.add_argument('--automl', type = str, default = None)
        parser.add_argument('--format', type = str, default = None)
        parser.add_argument('--runner', type = str, default = 'TS',
                help = f"[TS|Simple|CS...] for [TSRunner|SimpleRunner], default: TS")
        parser.add_argument('--debug', action = 'store_true')
        parser.add_argument('--data', type = str, default = None,
                help = 'appoint the path of data to replace samples in some calse,' \
                        'currently, only `export` were support')
        parser.add_argument('--seed', type = int, default = 10086)
        parser.add_argument('--amp', action = 'store_true')
        parser.add_argument('--cpu', action = 'store_true')
        parser.add_argument('--master-port', type = int, default = 54321)
        parser.add_argument('-c', '--config', required = True,
                help = f'plase specify the yaml config that your want to use')
        parser.add_argument('-m', '--mode', default = 'train')
        parser.add_argument('-j', '--num-workers', type = int, default = 0)
        parser.add_argument('--pred-save-path', default = None)
        parser.add_argument('--start_date', type = int, default = 0)
        parser.add_argument('--end_date', type = int, default = 1)
        parser.add_argument('--upath', type = str, default = None)

        args = parser.parse_args()
        
        # Auto-set experiment-id from config filename if not specified
        if not args.experiment_id and args.config:
            args.experiment_id = extract_experiment_id_from_config(args.config)
        
        run_with_args(args)

    