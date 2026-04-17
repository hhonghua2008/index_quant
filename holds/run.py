#!/usr/bin/env python3
"""
Hold 生成入口（不依赖 qlib）
输出 hold_top.csv 供 backtest 和 trader 使用
用法: python holds/run.py --config ./yamls/holds/holds.yaml
"""
import sys
import argparse
import yaml
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
holds_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(holds_dir))

from hold_utils import resolve_paths
from hold_generator import run as run_hold_generator


def main():
    parser = argparse.ArgumentParser(description='Hold 生成')
    parser.add_argument('--config', type=str, required=True, help='YAML 配置（holds.yaml）')
    args = parser.parse_args()

    if not Path(args.config).exists():
        raise FileNotFoundError(f'Config not found: {args.config}')

    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}

    resolve_paths(config, project_root)
    hold_df, output_path = run_hold_generator(config, project_root)
    print(f'  Hold 已输出: {output_path}')


if __name__ == '__main__':
    main()
