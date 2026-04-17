#!/usr/bin/env python3
"""
usim 模块入口：将 raw_data 转换为 usim 格式（仅 transformer）
用法: python usim/run.py -c yamls/usim/usim.yaml
"""
import os
import sys
import argparse
import yaml
from pathlib import Path

project_root = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(project_root))

from config.log_utils import get_logger
from usim.usim import UsimPipeline, load_config_from_yaml


def load_usim_transform_config(yaml_path: str):
    """从 YAML 加载 usim 配置，强制仅执行 transformer"""
    config = load_config_from_yaml(yaml_path)
    config.run_downloader = False
    config.run_transformer = True
    return config


def cmd_parser():
    parser = argparse.ArgumentParser(description='USIM Transformer: raw_data -> usim 格式')
    parser.add_argument('-c', '--config', type=str, required=True, help='YAML 配置文件路径')
    parser.add_argument('-l', '--log', type=str, default='./logs/usim.log', help='日志文件路径')
    return parser.parse_args()


if __name__ == '__main__':
    args = cmd_parser()
    config = load_usim_transform_config(args.config)
    logger = get_logger(args.log)
    pipeline = UsimPipeline(config, logger=logger)
    pipeline.run_transform()
