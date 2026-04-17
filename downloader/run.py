#!/usr/bin/env python3
"""
downloader 模块入口：从 tushare 下载原始数据到 raw_data
用法: python downloader/run.py -c yamls/downloader/downloader.yaml
独立于 usim，无依赖。
"""
import os
import sys
import argparse
import yaml
from pathlib import Path

project_root = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(project_root))

from config.log_utils import get_logger
from downloader.downloader import Downloader


def load_config(yaml_path: str) -> tuple:
    """从 YAML 加载 downloader 配置，返回 (config_dict, incremental)"""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        d = yaml.load(f, Loader=yaml.FullLoader) or {}
    dl = d.get('downloader', {})
    config = {
        'raw_data_path': d.get('raw_data_path', './run_dir/offline/raw_data'),
        'start_date': d.get('start_date', 20100101),
        'end_date': d.get('end_date', 20250101),
        'index': dl.get('index', d.get('index', {})),
        'download_market': d.get('download_market', True),
        'download_daily_basic': d.get('download_daily_basic', True),
        'download_finance': d.get('download_finance', True),
        'download_industry': d.get('download_industry', True),
        'download_index': d.get('download_index', True),
        'download_st_info': d.get('download_st_info', True),
        'download_etf_market': d.get('download_etf_market', False),
        'etf_ts_codes': d.get('etf_ts_codes') or dl.get('etf_ts_codes') or [],
        'download_index_market': d.get('download_index_market', False),
        'index_ts_codes': d.get('index_ts_codes') or dl.get('index_ts_codes') or [],
        'download_index_daily_basic': d.get('download_index_daily_basic', False),
    }
    incremental = d.get('incremental', True)
    return config, incremental


def cmd_parser():
    parser = argparse.ArgumentParser(description='Downloader: 从 tushare 下载原始数据')
    parser.add_argument('-c', '--config', type=str, required=True, help='YAML 配置文件路径')
    parser.add_argument('-l', '--log', type=str, default='./logs/downloader.log', help='日志文件路径')
    return parser.parse_args()


if __name__ == '__main__':
    args = cmd_parser()
    config, incremental = load_config(args.config)
    logger = get_logger(args.log)
    dl = Downloader(**config, logger=logger)
    dl.process(incremental=incremental)
