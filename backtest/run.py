#!/usr/bin/env python3
"""
回测入口：从 hold_top.csv 读取目标持仓，用 qlib HoldBasedStrategy 跑 PnL
用法: python backtest/backtest.py --config ./yamls/backtest/backtest.yaml
     或 python backtest/run.py --config ...（转发到 backtest.py）
"""
import sys
import argparse
import yaml
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

# 避免与第三方 backtest 包冲突，直接加载 backtest/backtest.py
import importlib.util
_spec = importlib.util.spec_from_file_location("_bt", project_root / "backtest" / "backtest.py")
_bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bt)
run_backtest = _bt.run


def main():
    parser = argparse.ArgumentParser(description='Hold 回测')
    parser.add_argument('--config', type=str, required=True, help='YAML 配置（backtest.yaml）')
    parser.add_argument('--log', type=str, default=None, help='log 路径（可选）')
    args = parser.parse_args()

    if not Path(args.config).exists():
        raise FileNotFoundError(f'Config not found: {args.config}')

    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}

    run_backtest(config, log_path=args.log)


if __name__ == '__main__':
    main()
