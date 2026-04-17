#!/usr/bin/env python3
"""
主程序入口

用法:
    python -m service.main --config yamls/service/service.yaml --date 20260127

broker 由 service.yaml 决定：futu（富途）或 huatai（华泰 QMT）
两者使用相同的交易流程：hold_top -> 目标仓位 -> 集合竞价先卖后买 -> 开盘后市价补单

动态加载：broker=futu 时仅加载 futu-api，broker=huatai 时仅加载 xtquant
"""

import argparse
import importlib
import json
import logging
import os
import sys
import yaml
from datetime import datetime
from typing import Optional, List, Dict, Any


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    root_logger = logging.getLogger()
    root_logger.handlers = []
    level = getattr(logging, log_level.upper(), logging.INFO)
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    handlers = []
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    handlers.append(console_handler)
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(log_format, date_format))
        handlers.append(file_handler)
    root_logger.setLevel(level)
    for handler in handlers:
        root_logger.addHandler(handler)
    if not log_file:
        logging.basicConfig(level=level, format=log_format, datefmt=date_format, force=True)


def _load_trader_module(broker: str):
    """Dynamic import: huatai -> xtquant only, futu -> futu-api only."""
    try:
        mod = importlib.import_module(f'.{broker}_trader', package='service')
    except (ImportError, ModuleNotFoundError):
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        mod = importlib.import_module(f'service.{broker}_trader')
    return mod


def _run_huatai_trader(config_dict, args) -> List[Dict[str, Any]]:
    huatai_trader = _load_trader_module('huatai')
    huatai_cfg = config_dict.get('huatai', {})
    if not huatai_cfg:
        raise ValueError("broker=huatai but huatai section missing in config")
    if not huatai_cfg.get('sync_hold_dir') or not huatai_cfg.get('hold_dir'):
        raise ValueError("huatai 需配置 sync_hold_dir 和 hold_dir")
    huatai_config = {
        'position_ratio': huatai_cfg.get('position_ratio', 1.0),
        'min_trade_amount': huatai_cfg.get('min_trade_amount', 2000),
        'huatai': {
            'path': huatai_cfg['path'],
            'session_id': huatai_cfg['session_id'],
            'account_id': huatai_cfg['account_id'],
            'sync_hold_dir': huatai_cfg.get('sync_hold_dir'),
            'hold_dir': huatai_cfg.get('hold_dir'),
        },
        'log_path': args.log or './logs/huatai_trader.log',
        'wait_sync_sec': getattr(args, 'wait_sync', -1),
    }
    return huatai_trader.run(huatai_config, skip_wait=getattr(args, 'skip_wait', False)) or []


def _run_futu_trader(config_dict, args) -> List[Dict[str, Any]]:
    # Workaround: futu-api needs protobuf<=3.20.x; if newer, use pure-Python impl
    if 'PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION' not in os.environ:
        os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
    futu_trader = _load_trader_module('futu')
    futu_cfg = config_dict.get('futu', {})
    if not futu_cfg:
        raise ValueError("broker=futu but futu section missing in config")
    hold_top_path = futu_cfg.get('hold_top_path')
    if not hold_top_path:
        raise ValueError("futu 需配置 hold_top_path（hold_top.csv 的完整路径）")
    if not os.path.exists(hold_top_path):
        raise FileNotFoundError(f"hold_top_path not found: {hold_top_path}")
    futu_config = {
        'hold_top_path': hold_top_path,
        'position_ratio': futu_cfg.get('position_ratio', 1.0),
        'min_trade_amount': futu_cfg.get('min_trade_amount', 2000),
        'futu': {
            'host': futu_cfg.get('host', '127.0.0.1'),
            'port': futu_cfg.get('port', 11111),
            'market': futu_cfg.get('market', 'CN'),
            'trd_env': futu_cfg.get('trd_env', 'SIMULATE'),
            'unlock_password': futu_cfg.get('unlock_password'),
        },
        'log_path': args.log or './logs/futu_trader.log',
    }
    return futu_trader.run(futu_config, skip_wait=getattr(args, 'skip_wait', False)) or []


def main():
    parser = argparse.ArgumentParser(description='交易执行服务（Futu/Huatai 统一流程）')
    parser.add_argument('--config', type=str, default='yamls/service/service.yaml', help='配置文件路径')
    parser.add_argument('--date', type=str, default=None, help='交易日期 YYYYMMDD')
    parser.add_argument('--log-level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--log', type=str, default=None, help='日志文件路径')
    parser.add_argument('--skip-wait', action='store_true', help='不等待集合竞价/开盘（仅计算目标与买卖列表，测试用）')
    parser.add_argument('--wait-sync', type=int, default=-1, help='等待 hold_top.csv 出现：-1 无限等待，0 不等待，>0 最多等 N 秒')
    args = parser.parse_args()

    config_path = args.config
    if config_path and not os.path.isabs(config_path):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.normpath(os.path.join(project_root, config_path))
    if not config_path or not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {args.config}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f) or {}

    common = config_dict.get('common', {})
    log_level = common.get('log_level', 'INFO')
    setup_logging(log_level, args.log)
    logger = logging.getLogger(__name__)

    broker = (config_dict.get('broker') or 'futu').lower().strip()
    logger.info(f"Broker: {broker}")

    try:
        if broker == 'huatai':
            result = _run_huatai_trader(config_dict, args)
        elif broker == 'futu':
            result = _run_futu_trader(config_dict, args)
        else:
            raise ValueError(f"Unknown broker: {broker}, use futu or huatai")

        # 写入结构化结果文件（供 notify 读取）
        if args.log and result:
            result_path = args.log.replace('.log', '_trader_result.json')
            result_dir = os.path.dirname(result_path)
            if result_dir and not os.path.exists(result_dir):
                os.makedirs(result_dir, exist_ok=True)
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            logger.info(f"Trader result written to {result_path}")
    except Exception as e:
        logger.exception(str(e))
        raise


if __name__ == '__main__':
    main()
