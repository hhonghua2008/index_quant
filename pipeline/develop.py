#!/usr/bin/env python3
"""
实验流程自动化脚本（develop pipeline）
用于确定 rama 特征、atom 模型、holds 策略的实验流程。

与 pipeline.py 的主要区别：
1. pipeline.py: 已有确定的 rama 特征、atom 模型、holds 策略，只需 predict 上线
2. develop.py: 实验流程，需通过实验确定 rama 特征、atom 模型、holds 策略

日期分段（参考 develop.md）：
- train_start_date, train_end_date: rama 挖掘只用 train 数据；atom 训练用 train 数据
- eval_start_date, eval_end_date: atom 训练时的验证集
- predict_start_date, predict_end_date: rama dump 覆盖 train+eval+predict 全量；atom predict、holds、backtest 用 predict 段

流程差异：
- rama: 先 mine（特征挖掘）再 dump（pipeline 直接 dump）
- atom: 先 train 再 predict（pipeline 直接 predict）
"""

import os
import sys
import yaml
import argparse
import subprocess
import json
import hashlib
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import shutil
import warnings

project_root = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(project_root))

from config.log_utils import get_logger
from config.env_utils import require_tushare_token

# 复用 pipeline 的公共函数
from pipeline.pipeline import (
    date_to_int,
    int_to_date,
    get_offset_trading_date,
    update_yaml_config,
    run_command,
)


def _parse_date(val):
    """解析日期为整数"""
    if val is None or (isinstance(val, str) and val.lower() == 'null'):
        return None
    if isinstance(val, str):
        return int(val)
    return int(val)


def calculate_develop_dates(
    train_start_date=None,
    train_end_date=None,
    eval_start_date=None,
    eval_end_date=None,
    predict_start_date=None,
    predict_end_date=None,
    backdays=365,
    udata_path=None,
):
    """
    计算 develop 流程的日期范围，并校验合理性。
    
    Returns:
        dict: 包含 train_start_date, train_end_date, eval_start_date, eval_end_date,
              predict_start_date, predict_end_date, usim_start_date, usim_end_date
    """
    train_start_date = _parse_date(train_start_date)
    train_end_date = _parse_date(train_end_date)
    eval_start_date = _parse_date(eval_start_date)
    eval_end_date = _parse_date(eval_end_date)
    predict_start_date = _parse_date(predict_start_date)
    predict_end_date = _parse_date(predict_end_date)

    if not all([train_start_date, train_end_date, predict_start_date, predict_end_date]):
        raise ValueError(
            "develop 流程必须指定 train_start_date, train_end_date, predict_start_date, predict_end_date"
        )

    # eval 可选，默认与 predict 相同
    if eval_start_date is None:
        eval_start_date = predict_start_date
    if eval_end_date is None:
        eval_end_date = predict_end_date

    # 校验：train_end < eval_start <= eval_end <= predict_end
    if train_end_date >= eval_start_date:
        raise ValueError(
            f"train_end_date ({train_end_date}) 应小于 eval_start_date ({eval_start_date})"
        )
    if eval_start_date > eval_end_date:
        raise ValueError(
            f"eval_start_date ({eval_start_date}) 应小于等于 eval_end_date ({eval_end_date})"
        )
    if eval_end_date > predict_end_date:
        raise ValueError(
            f"eval_end_date ({eval_end_date}) 应小于等于 predict_end_date ({predict_end_date})"
        )

    # usim 需要覆盖全量：从 train_start - backdays 到 predict_end
    try:
        usim_start_date = get_offset_trading_date(
            train_start_date, udata_path, offset=-backdays, use_tushare=True
        )
    except (ValueError, ImportError) as e:
        warnings.warn(f"无法基于交易日计算 usim_start_date（{e}），将使用日历天数")
        start_dt = int_to_date(train_start_date)
        usim_start_dt = start_dt - timedelta(days=backdays)
        usim_start_date = date_to_int(usim_start_dt)

    usim_end_date = predict_end_date

    return {
        'train_start_date': train_start_date,
        'train_end_date': train_end_date,
        'eval_start_date': eval_start_date,
        'eval_end_date': eval_end_date,
        'predict_start_date': predict_start_date,
        'predict_end_date': predict_end_date,
        'usim_start_date': usim_start_date,
        'usim_end_date': usim_end_date,
    }


class DevelopPipeline:
    """实验流程管理器"""

    def __init__(
        self,
        train_start_date=None,
        train_end_date=None,
        eval_start_date=None,
        eval_end_date=None,
        predict_start_date=None,
        predict_end_date=None,
        backdays=365,
        base_dir=None,
        raw_data_dir=None,
        usim_dir=None,
        rama_dir=None,
        atom_dir=None,
        holds_dir=None,
        backtest_dir=None,
        trader_dir=None,
        usim_raw_dir=None,
        config_templates=None,
        resource_dir=None,
        logger=None,
    ):
        self.backdays = backdays

        # 尝试获取 udata_path（用于 get_offset_trading_date）
        if usim_dir:
            usim_dir_path = Path(usim_dir)
            udata_path = str(usim_dir_path if usim_dir_path.is_absolute() else project_root / usim_dir_path)
        else:
            udata_path = None
            if base_dir is None:
                temp_base_dir = project_root / 'run_dir' / 'offline'
            else:
                base_dir_path = Path(base_dir)
                temp_base_dir = (
                    base_dir_path if base_dir_path.is_absolute() else project_root / base_dir_path
                )
            if temp_base_dir.exists():
                for prev_date_dir in sorted(temp_base_dir.glob('*/usim'), reverse=True):
                    if (prev_date_dir / 'dates.npy').exists():
                        udata_path = str(prev_date_dir)
                        break

        dates = calculate_develop_dates(
            train_start_date=train_start_date,
            train_end_date=train_end_date,
            eval_start_date=eval_start_date,
            eval_end_date=eval_end_date,
            predict_start_date=predict_start_date,
            predict_end_date=predict_end_date,
            backdays=backdays,
            udata_path=udata_path,
        )

        self.train_start_date = dates['train_start_date']
        self.train_end_date = dates['train_end_date']
        self.eval_start_date = dates['eval_start_date']
        self.eval_end_date = dates['eval_end_date']
        self.predict_start_date = dates['predict_start_date']
        self.predict_end_date = dates['predict_end_date']
        self.usim_start_date = dates['usim_start_date']
        self.usim_end_date = dates['usim_end_date']

        # 用于 holds/backtest 的日期
        self.start_date = self.predict_start_date
        self.end_date = self.predict_end_date

        # 使用 predict_end_date 作为本次实验的目录名
        self.date_str = str(self.predict_end_date)

        if base_dir is None:
            self.base_dir = project_root / 'run_dir' / 'offline' / 'develop'
        else:
            base_dir_path = Path(base_dir)
            self.base_dir = (
                base_dir_path if base_dir_path.is_absolute() else project_root / base_dir_path
            )

        self.date_dir = self.base_dir / self.date_str

        def _resolve_path(val, default):
            if val is None:
                return default
            p = Path(val)
            return p if p.is_absolute() else project_root / p

        # 各模块 dir：优先用模块 section 中的 dir，其次用顶层 xxx_dir，未配置则用 base_dir 默认
        _raw = raw_data_dir if raw_data_dir is not None else (usim_raw_dir if usim_dir and usim_raw_dir else None)
        self.raw_data_dir = _resolve_path(_raw, self.base_dir / 'raw_data')
        self.usim_dir = _resolve_path(usim_dir, self.date_dir / 'usim')
        self.rama_db_dir = _resolve_path(rama_dir, self.date_dir / 'rama')
        self.features_daily_label_dir = self.date_dir / 'features' / 'daily_label'
        self.features_daily_m_dir = self.date_dir / 'features' / 'daily_m'
        self.predictions_dir = self.date_dir / 'predictions'
        _atom_dir = _resolve_path(atom_dir, self.date_dir / 'atom')
        self.atom_checkpoint_dir = _atom_dir / 'checkpoint'
        self.holds_dir = _resolve_path(holds_dir, self.date_dir / 'holds')
        _backtest_dir = _resolve_path(backtest_dir, self.holds_dir)  # 默认输出到 holds_dir
        self.trader_dir = _resolve_path(trader_dir, self.date_dir / 'trader')
        self.atom_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.backtest_output_dir = _backtest_dir  # backtest 输出目录
        self.resource_dir = resource_dir  # 如 resource/openclaw，用于解析 template/model 等相对路径

        self.log_dir = self.date_dir / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir = self.date_dir / 'yamls'
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # 配置模板
        if config_templates is None:
            self.config_templates = {
                'downloader': project_root / 'yamls' / 'downloader' / 'downloader.yaml',
                'usim': project_root / 'yamls' / 'usim' / 'usim.yaml',
                'rama_daily_label': project_root / 'yamls' / 'rama' / 'dump_label.yaml',
                'holds': project_root / 'yamls' / 'holds' / 'holds.yaml',
                'backtest': project_root / 'yamls' / 'backtest' / 'backtest.yaml',
                'trader': project_root / 'yamls' / 'trader' / 'trader.yaml',
                'rama_configs': [
                    {
                        'name': 'daily_m',
                        'mine_template': project_root / 'yamls' / 'rama' / 'daily_m.yaml',
                        'dump_template': project_root / 'yamls' / 'rama' / 'dump_daily_m.yaml',
                        'output_dir': 'features/daily_m',
                        'db_name': 'daily_m.db',
                    },
                ],
                'atom_configs': [
                    {
                        'name': 'daily_m',
                        'template': project_root / 'yamls' / 'atom' / 'daily_m.yaml',
                        'model_output_dir': None,  # 使用 date_dir/atom/checkpoint
                        'output_dir': 'predictions/pred_daily_m',
                        'csv_name': 'daily_m.csv',
                        'feature_name': 'fea_daily_m',
                        'feature_dir': 'features/daily_m',
                    },
                ],
            }
            self.holds_options = {
                'strategy': 'TopkDropoutStrategy',
                'pred_signals': [{'file': 'predictions/pred_daily_m/daily_m.csv', 'weight': 1.0}],
                'topk': 20,
                'n_drop': 5,
                'weight_method': 'equal',
            }
            self.backtest_options = {}
        else:
            self._apply_config_templates(config_templates)

        if logger is None:
            self.logger = get_logger(str(self.log_dir / 'develop_pipeline.log'))
        else:
            self.logger = logger

        self.logger.info("=" * 70)
        self.logger.info("实验流程初始化 (DevelopPipeline)")
        self.logger.info("=" * 70)
        self.logger.info(f"train: {self.train_start_date} ~ {self.train_end_date}")
        self.logger.info(f"eval:  {self.eval_start_date} ~ {self.eval_end_date}")
        self.logger.info(f"predict: {self.predict_start_date} ~ {self.predict_end_date}")
        self.logger.info(f"usim:  {self.usim_start_date} ~ {self.usim_end_date}")
        self.logger.info(f"base_dir: {self.base_dir}")
        self.logger.info(f"date_dir: {self.date_dir}")
        self.logger.info(f"raw_data_dir: {self.raw_data_dir}")
        self.logger.info(f"usim_dir: {self.usim_dir}")
        self.logger.info(f"rama_dir: {self.rama_db_dir}")
        self.logger.info("=" * 70)

    def _process_path(self, path, root=None, base='yamls'):
        """
        处理路径。当 resource_dir 已设置且 path 为简单文件名（不含 /）时，解析为 resource_dir/base/path
        base='' 时解析为 resource_dir/path（如 model_output_dir: models -> resource_dir/models）
        """
        root = root or project_root
        path_str = str(path)
        p = Path(path)
        if p.is_absolute():
            return p
        if self.resource_dir and '/' not in path_str:
            if base:
                return root / self.resource_dir / base / path_str
            return root / self.resource_dir / path_str
        return root / p

    def _apply_config_templates(self, config_templates):
        self.config_templates = {}
        if isinstance(config_templates, dict):
            if 'downloader' in config_templates:
                dl = config_templates['downloader']
                if isinstance(dl, dict) and 'template' in dl:
                    self.config_templates['downloader'] = self._process_path(dl['template'], base='yamls')
                else:
                    self.config_templates['downloader'] = self._process_path(dl, base='yamls')
            else:
                self.config_templates['downloader'] = project_root / 'yamls' / 'downloader' / 'downloader.yaml'

            if 'usim' in config_templates:
                usim = config_templates['usim']
                if isinstance(usim, dict) and 'template' in usim:
                    self.config_templates['usim'] = self._process_path(usim['template'], base='yamls')
                else:
                    self.config_templates['usim'] = self._process_path(usim, base='yamls')

            if 'rama' in config_templates:
                rama = config_templates['rama']
                if isinstance(rama, dict):
                    label_cfg = rama.get('label') or rama.get('daily_label')
                    if label_cfg:
                        t = label_cfg.get('template') if isinstance(label_cfg, dict) else label_cfg
                        self.config_templates['rama_daily_label'] = self._process_path(t, base='yamls')
                    features = rama.get('features') or rama.get('configs')
                    if features:
                        self.config_templates['rama_configs'] = []
                        for f in features:
                            item = {}
                            for k, v in f.items():
                                if k in ('mine_template', 'dump_template') and v:
                                    item[k] = self._process_path(v, base='yamls')
                                elif k == 'template':
                                    item['dump_template'] = self._process_path(v, base='yamls')
                                    if 'mine_template' not in item:
                                        # 从 dump 名推导 mine：dump_daily_m -> daily_m
                                        base = Path(v).stem
                                        if base.startswith('dump_'):
                                            mine_name = base[5:] + '.yaml'
                                            item['mine_template'] = self._process_path(
                                                mine_name, base='yamls'
                                            )
                                else:
                                    item[k] = v
                            if 'db_name' not in item and 'name' in item:
                                item['db_name'] = f"{item['name']}.db"
                            self.config_templates['rama_configs'].append(item)

            if 'atom' in config_templates:
                atom = config_templates['atom']
                models = atom.get('models') or atom.get('configs')
                if models:
                    self.config_templates['atom_configs'] = []
                    for m in models:
                        item = {}
                        for k, v in m.items():
                            if k in ('template', 'model_path', 'model_output_dir') and v:
                                if isinstance(v, str) and '/' not in v:
                                    # model_path -> models/xxx.pth, model_output_dir -> models (目录)
                                    base = 'models' if k == 'model_path' else ('' if k == 'model_output_dir' else 'yamls')
                                    item[k] = self._process_path(v, base=base)
                                else:
                                    item[k] = self._process_path(v) if isinstance(v, str) and not Path(v).is_absolute() else v
                            else:
                                item[k] = v
                        self.config_templates['atom_configs'].append(item)

            if 'holds' in config_templates:
                h = config_templates['holds']
                t = h.get('template') if isinstance(h, dict) else h
                self.config_templates['holds'] = self._process_path(t, base='yamls')
                self.holds_options = {k: v for k, v in (h or {}).items() if k != 'template'}
            else:
                self.holds_options = {}

            if 'backtest' in config_templates:
                b = config_templates['backtest']
                t = b.get('template') if isinstance(b, dict) else b
                self.config_templates['backtest'] = self._process_path(t, base='yamls')
                self.backtest_options = {k: v for k, v in (b or {}).items() if k != 'template'}
            else:
                self.backtest_options = {}

            if 'trader' in config_templates:
                tr = config_templates['trader']
                t = tr.get('template') if isinstance(tr, dict) else tr
                self.config_templates['trader'] = self._process_path(t, base='yamls')

        if not self.holds_options.get('pred_signals') and self.config_templates.get('atom_configs'):
            self.holds_options['pred_signals'] = []
            for m in self.config_templates['atom_configs']:
                out_dir = m.get('output_dir', f"predictions/pred_{m.get('name', 'daily_m')}")
                csv_name = m.get('csv_name', f"{m.get('name', 'daily_m')}.csv")
                self.holds_options['pred_signals'].append({
                    'file': f"{out_dir}/{csv_name}",
                    'weight': 1.0,
                })

    def step1_downloader(self):
        """步骤1a: 下载原始数据到 raw_data（增量模式）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤1a: Downloader 下载原始数据")
        self.logger.info("=" * 70)

        tpl = self.config_templates.get('downloader')
        if not tpl or not Path(tpl).exists():
            raise FileNotFoundError(f"downloader 模板不存在: {tpl}")

        temp_config = self.config_dir / 'downloader.yaml'
        updates = {
            'raw_data_path': str(self.raw_data_dir),
            'start_date': self.usim_start_date,
            'end_date': self.usim_end_date,
            'incremental': True,
        }
        update_yaml_config(tpl, updates, temp_config)

        log_file = self.log_dir / 'downloader.log'
        run_command(
            ['python', 'downloader/run.py', '-c', str(temp_config), '--log', str(log_file)],
            self.logger,
        )
        self.logger.info("步骤1a完成: Downloader")
        return temp_config

    def step2_usim(self):
        """步骤1b: USIM 转换（raw_data -> usim 格式，增量模式）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤1b: USIM 转换")
        self.logger.info("=" * 70)

        temp_config = self.config_dir / 'usim.yaml'
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        updates = {
            'raw_data_path': str(self.raw_data_dir),
            'start_date': self.usim_start_date,
            'end_date': self.usim_end_date,
            'upath': upath,
            'incremental_transform': True,
        }
        update_yaml_config(self.config_templates['usim'], updates, temp_config)

        log_file = self.log_dir / 'usim.log'
        run_command(
            ['python', 'usim/run.py', '-c', str(temp_config), '--log', str(log_file)],
            self.logger,
        )
        self.logger.info("步骤1b完成: USIM")
        return temp_config

    def step2_rama_mine(self):
        """步骤2a: RAMA 特征挖掘（仅用 train 数据）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤2a: RAMA 特征挖掘（train 数据）")
        self.logger.info("=" * 70)

        self.rama_db_dir.mkdir(parents=True, exist_ok=True)
        rama_configs = self.config_templates.get('rama_configs', [])

        if not rama_configs:
            raise ValueError("未配置 rama_configs（需包含 mine_template）")

        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        temp_configs = []

        rama_section = self.config_templates.get('rama', {})
        if not isinstance(rama_section, dict):
            rama_section = {}
        rama_targets = rama_section.get('targets')
        rama_target_weights = rama_section.get('target_weights')

        for rc in rama_configs:
            name = rc['name']
            mine_tpl = rc.get('mine_template')
            if not mine_tpl or not Path(mine_tpl).exists():
                self.logger.warning(f"rama {name} 无 mine_template，跳过挖掘")
                continue

            db_name = rc.get('db_name', f'{name}.db')
            db_path = str(self.rama_db_dir / db_name)

            temp_config = self.config_dir / f'rama_mine_{name}.yaml'
            updates = {
                'data.upath': upath,
                'data.start_date': self.train_start_date,
                'data.end_date': self.train_end_date,
                'sql.options.database': db_path,
            }
            targets = rc.get('targets') or rama_targets
            target_weights = rc.get('target_weights') or rama_target_weights
            if targets is not None:
                updates['targets'] = targets
                updates['target'] = None
                if target_weights is not None:
                    updates['target_weights'] = target_weights
            update_yaml_config(mine_tpl, updates, temp_config)

            log_file = self.log_dir / f'rama_mine_{name}.log'
            cmd = [
                'python', 'main_rama.py',
                str(temp_config),
                '--runner', 'BeamsearchRunner',
                '--log', str(log_file),
                '--log-level', 'DEBUG',
            ]
            run_command(cmd, self.logger)
            temp_configs.append(temp_config)

        self.logger.info("步骤2a完成: RAMA 特征挖掘")
        return temp_configs

    def step2_rama_dump(self):
        """步骤2b: RAMA 特征 dump（dump 全量 train+eval+predict 供 atom 使用）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤2b: RAMA 特征 dump（全量数据）")
        self.logger.info("=" * 70)

        rama_configs = self.config_templates.get('rama_configs', [])
        dump_start = self.train_start_date
        dump_end = self.predict_end_date
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        temp_configs = []

        for rc in rama_configs:
            name = rc['name']
            dump_tpl = rc.get('dump_template')
            if not dump_tpl or not Path(dump_tpl).exists():
                self.logger.warning(f"rama {name} 无 dump_template，跳过 dump")
                continue

            output_dir = rc.get('output_dir', f'features/{name}')
            feature_dir = self.date_dir / output_dir
            feature_dir.mkdir(parents=True, exist_ok=True)

            db_name = rc.get('db_name', f'{name}.db')
            db_path = str(self.rama_db_dir / db_name)

            temp_config = self.config_dir / f'dump_{name}.yaml'
            updates = {
                'data.upath': upath,
                'data.start_date': dump_start,
                'data.end_date': dump_end,
                'path': str(feature_dir / 'features.npy'),
                'sql.options.database': db_path,
            }
            update_yaml_config(dump_tpl, updates, temp_config)

            log_file = self.log_dir / f'rama_dump_{name}.log'
            cmd = [
                'python', 'main_rama.py',
                str(temp_config),
                '--runner', 'DumpRunner',
                '--log', str(log_file),
                '--log-level', 'DEBUG',
            ]
            run_command(cmd, self.logger)
            temp_configs.append(temp_config)

        self.logger.info("步骤2b完成: RAMA 特征 dump")
        return temp_configs

    def step3_rama_label(self):
        """步骤3: RAMA 标签 dump（全量，与特征日期对齐）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤3: RAMA 标签 dump")
        self.logger.info("=" * 70)

        self.features_daily_label_dir.mkdir(parents=True, exist_ok=True)
        temp_config = self.config_dir / 'dump_label.yaml'
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        dump_start = self.train_start_date
        dump_end = self.predict_end_date

        updates = {
            'data.upath': upath,
            'data.start_date': dump_start,
            'data.end_date': dump_end,
            'path': str(self.features_daily_label_dir / 'label.npy'),
        }
        update_yaml_config(
            self.config_templates['rama_daily_label'],
            updates,
            temp_config,
        )

        log_file = self.log_dir / 'rama_daily_label.log'
        run_command(
            [
                'python', 'main_rama.py',
                str(temp_config),
                '--runner', 'DumpRunner',
                '--log', str(log_file),
                '--log-level', 'DEBUG',
            ],
            self.logger,
        )
        self.logger.info("步骤3完成: RAMA 标签 dump")
        return temp_config

    def step4_atom_train(self):
        """步骤4a: ATOM 模型训练（train 数据）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤4a: ATOM 模型训练")
        self.logger.info("=" * 70)

        atom_configs = self.config_templates.get('atom_configs', [])
        if not atom_configs:
            raise ValueError("未配置 atom_configs")

        label_file = self.features_daily_label_dir / 'label.npy'
        if not label_file.exists():
            raise FileNotFoundError(f"标签文件不存在: {label_file}，请先执行 step3")

        label_shape = list(np.load(str(label_file), allow_pickle=True).shape)
        temp_configs = []

        for ac in atom_configs:
            name = ac['name']
            tpl = ac['template']
            feature_dir_name = ac.get('feature_dir', f'features/{name}')
            feature_dir = self.date_dir / feature_dir_name
            feature_file = feature_dir / 'features.npy'

            if not feature_file.exists():
                raise FileNotFoundError(f"特征文件不存在: {feature_file}")

            feature_shape = list(np.load(str(feature_file), allow_pickle=True).shape)
            feature_name = ac.get('feature_name', f'fea_{name}')

            # develop 流程：train 的 checkpoint 统一保存到 atom_dir/checkpoint
            checkpoint_dir = self.atom_checkpoint_dir

            temp_config = self.config_dir / f'atom_train_{name}.yaml'
            with open(tpl, 'r', encoding='utf-8') as f:
                orig = yaml.load(f, Loader=yaml.FullLoader)

            predict_sub = orig.get('data', {}).get('predict', {}).get('subdataset_list', [])
            label_idx = feature_idx = None
            for i, sub in enumerate(predict_sub):
                if isinstance(sub, dict):
                    for k in sub.keys():
                        if k == 'label':
                            label_idx = i
                        elif k == feature_name:
                            feature_idx = i

            updates = {
                'data.train.start_date': self.train_start_date,
                'data.train.end_date': self.train_end_date,
                'data.eval.start_date': self.eval_start_date,
                'data.eval.end_date': self.eval_end_date,
                'data.train.valid': str(self.features_daily_label_dir / 'valid.npy'),
                'data.eval.valid': str(self.features_daily_label_dir / 'valid.npy'),
                'main.checkpoint_dir': str(checkpoint_dir),
                'main.logs_path': str(self.log_dir / 'atom'),
                # 多模型训练时，强制覆盖 model.name，避免 checkpoint 文件名冲突
                'model.name': name,
            }
            if label_idx is not None:
                updates[f'data.train.subdataset_list.{label_idx}.label.data_path'] = str(
                    self.features_daily_label_dir
                )
                updates[f'data.train.subdataset_list.{label_idx}.label.shape'] = label_shape
                updates[f'data.eval.subdataset_list.{label_idx}.label.data_path'] = str(
                    self.features_daily_label_dir
                )
                updates[f'data.eval.subdataset_list.{label_idx}.label.shape'] = label_shape
            if feature_idx is not None:
                updates[f'data.train.subdataset_list.{feature_idx}.{feature_name}.data_path'] = str(
                    feature_dir
                )
                updates[f'data.train.subdataset_list.{feature_idx}.{feature_name}.shape'] = feature_shape
                updates[f'data.eval.subdataset_list.{feature_idx}.{feature_name}.data_path'] = str(
                    feature_dir
                )
                updates[f'data.eval.subdataset_list.{feature_idx}.{feature_name}.shape'] = feature_shape

            update_yaml_config(tpl, updates, temp_config)

            run_command(
                [
                    'python', 'main_atom.py',
                    'train',
                    '-c', str(temp_config),
                    '--runner', 'Simple',
                ],
                self.logger,
            )
            temp_configs.append(temp_config)

        self.logger.info("步骤4a完成: ATOM 训练")
        return temp_configs

    def step4_atom_predict(self):
        """步骤4b: ATOM 模型预测（predict 数据）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤4b: ATOM 模型预测")
        self.logger.info("=" * 70)

        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        atom_configs = self.config_templates.get('atom_configs', [])
        # 使用 develop.yaml 中的 predict_start_date / predict_end_date
        predict_start = self.predict_start_date
        predict_end = self.predict_end_date

        label_file = self.features_daily_label_dir / 'label.npy'
        if not label_file.exists():
            raise FileNotFoundError(f"标签文件不存在: {label_file}")
        label_shape = list(np.load(str(label_file), allow_pickle=True).shape)
        temp_configs = []

        for ac in atom_configs:
            name = ac['name']
            tpl = ac['template']
            # develop 流程：predict 的 model_path 使用 train 的 checkpoint 输出（atom_dir/checkpoint/xxx.best.pth.tar）
            model_path = self.atom_checkpoint_dir / f'{name}.best.pth.tar'

            if not model_path.exists():
                raise FileNotFoundError(f"模型文件不存在: {model_path}，请先执行 step4_atom_train")

            output_dir = ac.get('output_dir', f'predictions/pred_{name}')
            feature_dir_name = ac.get('feature_dir', f'features/{name}')
            feature_dir = self.date_dir / feature_dir_name
            feature_file = feature_dir / 'features.npy'
            feature_name = ac.get('feature_name', f'fea_{name}')

            if not feature_file.exists():
                raise FileNotFoundError(f"特征文件不存在: {feature_file}")

            feature_shape = list(np.load(str(feature_file), allow_pickle=True).shape)
            pred_output_dir = self.date_dir / output_dir
            pred_output_dir.mkdir(parents=True, exist_ok=True)

            with open(tpl, 'r', encoding='utf-8') as f:
                orig = yaml.load(f, Loader=yaml.FullLoader)
            predict_sub = orig.get('data', {}).get('predict', {}).get('subdataset_list', [])
            label_idx = feature_idx = None
            for i, sub in enumerate(predict_sub):
                if isinstance(sub, dict):
                    for k in sub.keys():
                        if k == 'label':
                            label_idx = i
                        elif k == feature_name:
                            feature_idx = i

            temp_config = self.config_dir / f'atom_predict_{name}.yaml'
            valid_path = str(self.features_daily_label_dir / 'valid.npy')
            updates = {
                'data.predict.start_date': predict_start,
                'data.predict.end_date': predict_end,
                'data.predict.export_result_dir': str(pred_output_dir),
                'data.predict.valid': valid_path,
                'data.predict.model_path': str(model_path),
                'data.train.valid': valid_path,
                'data.eval.valid': valid_path,
                'main.checkpoint_dir': str(self.atom_checkpoint_dir),
                'main.logs_path': str(self.log_dir / 'atom'),
                # 与 train 保持一致，确保 predict 阶段模型名绑定当前配置
                'model.name': name,
            }
            if label_idx is not None:
                updates[f'data.predict.subdataset_list.{label_idx}.label.data_path'] = str(
                    self.features_daily_label_dir
                )
                updates[f'data.predict.subdataset_list.{label_idx}.label.shape'] = label_shape
            if feature_idx is not None:
                updates[f'data.predict.subdataset_list.{feature_idx}.{feature_name}.data_path'] = str(
                    feature_dir
                )
                updates[f'data.predict.subdataset_list.{feature_idx}.{feature_name}.shape'] = feature_shape

            update_yaml_config(tpl, updates, temp_config)

            upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
            run_command(
                [
                    'python', 'main_atom.py',
                    'predict',
                    '-c', str(temp_config),
                    '--upath', upath,
                    '--runner', 'Simple',
                    '--experiment-id', name,
                ],
                self.logger,
            )
            temp_configs.append(temp_config)

        self.logger.info("步骤4b完成: ATOM 预测")
        return temp_configs

    def step5_holds(self):
        """步骤5: Hold 生成"""
        self.logger.info("=" * 70)
        self.logger.info("步骤5: Hold 生成")
        self.logger.info("=" * 70)

        if 'holds' not in self.config_templates:
            raise ValueError("未配置 holds")

        template_path = self.config_templates['holds']
        if not Path(template_path).exists():
            raise FileNotFoundError(f"holds 模板不存在: {template_path}")

        opts = getattr(self, 'holds_options', {}) or {}
        updates = {
            'base_dir': str(self.base_dir),
            'date': self.date_str,
            'hold_output_dir': str(self.holds_dir),
            'hold_output': 'hold_top.csv',
            'usim_path': str(self.usim_dir),
        }
        pred_signals = opts.get('pred_signals') or opts.get('signals')
        if pred_signals:
            resolved = []
            for s in pred_signals:
                fp = s.get('file') or s.get('path') if isinstance(s, dict) else s
                w = s.get('weight', 1.0) if isinstance(s, dict) else 1.0
                if not Path(fp).is_absolute():
                    fp = str(self.date_dir / fp)
                resolved.append({'file': fp, 'weight': w})
            updates['pred_signals'] = resolved
        for k in [
            'strategy', 'topk', 'n_drop', 'weight_method', 'weight_method_kwargs',
            'stop_loss', 'max_stocks_per_class', 'max_stocks_per_industry',
            'class_type', 'industry_type', 'class_indices', 'index_pool', 'vol_scaling',
        ]:
            if k in opts:
                updates[k] = opts[k]
        updates['start_date'] = self.predict_start_date
        updates['end_date'] = self.predict_end_date

        temp_config = self.config_dir / 'holds.yaml'
        update_yaml_config(template_path, updates, temp_config)

        run_command(
            ['python', 'holds/run.py', '--config', str(temp_config)],
            self.logger,
        )
        self.logger.info("步骤5完成: Hold 生成")
        return temp_config

    def step6_backtest(self):
        """步骤6: 回测"""
        self.logger.info("=" * 70)
        self.logger.info("步骤6: 回测")
        self.logger.info("=" * 70)

        hold_file = self.holds_dir / 'hold_top.csv'
        if not hold_file.exists():
            raise FileNotFoundError(f"持仓文件不存在: {hold_file}")

        if 'backtest' not in self.config_templates:
            raise ValueError("未配置 backtest")

        template_path = self.config_templates['backtest']
        if not Path(template_path).exists():
            raise FileNotFoundError(f"backtest 模板不存在: {template_path}")

        opts = dict(getattr(self, 'backtest_options', {}) or {})
        out_dir = getattr(self, 'backtest_output_dir', self.holds_dir)
        updates = dict(opts)
        updates.update(
            {
                'base_dir': str(self.base_dir),
                'date': self.date_str,
                'usim_path': str(self.usim_dir),
                'qlib_dir': str(out_dir / 'qlib'),
                'output_dir': str(out_dir),
                'hold_path': str(hold_file),
                'start_date': self.predict_start_date,
                'end_date': self.predict_end_date,
            }
        )

        temp_config = self.config_dir / 'backtest.yaml'
        update_yaml_config(template_path, updates, temp_config)

        run_command(
            [
                'python', 'backtest/backtest.py',
                '--config', str(temp_config),
                '--log', str(self.log_dir / 'backtest.log'),
            ],
            self.logger,
        )
        self.logger.info("步骤6完成: 回测")
        return temp_config

    def step7_trader(self):
        """步骤7: Trader 持仓分析"""
        self.logger.info("=" * 70)
        self.logger.info("步骤7: Trader 持仓分析")
        self.logger.info("=" * 70)

        if 'trader' not in self.config_templates:
            raise ValueError("未找到 trader 配置，请在 config_templates 中配置 trader")

        template_path = self.config_templates['trader']
        if not Path(template_path).exists():
            raise FileNotFoundError(f"trader 模板不存在: {template_path}")

        hold_file = self.holds_dir / 'hold_top.csv'
        if not hold_file.exists():
            raise FileNotFoundError(f"持仓文件不存在: {hold_file}，请先执行 step5_holds")

        temp_config = self.config_dir / 'trader.yaml'
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        updates = {
            'hold_path': str(hold_file),
            'upath': upath,
            'start_date': self.predict_start_date,
            'end_date': self.predict_end_date,
        }
        opts = dict(getattr(self, 'backtest_options', {}) or {})
        for k in ('split_date', 'init_cash', 'trade_fee', 'sell_tax'):
            if k in opts:
                updates[k] = opts[k]
        update_yaml_config(template_path, updates, temp_config)

        log_file = self.log_dir / 'trader.log'
        run_command(
            [
                'python', 'trader/trader.py',
                '--config', str(temp_config),
                '--log', str(log_file),
            ],
            self.logger,
        )
        self.logger.info("步骤7完成: Trader 持仓分析")
        return temp_config

    def _get_progress_file(self):
        """获取进度文件路径"""
        return self.config_dir / 'progress.json'

    def _get_config_hash(self):
        """计算配置的哈希值，用于判断配置是否相同"""
        config_str = json.dumps({
            'train_start_date': self.train_start_date,
            'train_end_date': self.train_end_date,
            'eval_start_date': self.eval_start_date,
            'eval_end_date': self.eval_end_date,
            'predict_start_date': self.predict_start_date,
            'predict_end_date': self.predict_end_date,
            'base_dir': str(self.base_dir),
            'raw_data_dir': str(self.raw_data_dir),
            'usim_dir': str(self.usim_dir),
            'rama_dir': str(self.rama_db_dir),
            'atom_dir': str(self.atom_checkpoint_dir.parent),
            'holds_dir': str(self.holds_dir),
            'backtest_dir': str(getattr(self, 'backtest_output_dir', self.holds_dir)),
            'trader_dir': str(getattr(self, 'trader_dir', self.date_dir / 'trader')),
        }, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()

    def _load_progress(self):
        """加载执行进度"""
        progress_file = self._get_progress_file()
        self.logger.info(f"尝试加载进度文件: {progress_file}")
        if progress_file.exists():
            try:
                with open(progress_file, 'r', encoding='utf-8') as f:
                    progress = json.load(f)
                self.logger.info(f"成功加载进度文件，已完成步骤: {progress.get('completed_steps', [])}")
                saved_hash = progress.get('config_hash')
                current_hash = self._get_config_hash()
                if saved_hash == current_hash:
                    self.logger.info(f"配置哈希匹配，将从中断处继续执行")
                    return progress
                else:
                    self.logger.info(f"配置已更改，重新开始执行")
            except Exception as e:
                self.logger.warning(f"加载进度文件失败: {e}，重新开始执行", exc_info=True)
        else:
            self.logger.info(f"进度文件不存在，将从头开始执行")
        return {'completed_steps': [], 'config_hash': None}

    def _save_progress(self, completed_steps):
        """保存执行进度"""
        progress_file = self._get_progress_file()
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress = {
            'completed_steps': completed_steps,
            'config_hash': self._get_config_hash(),
            'last_update': datetime.now().isoformat()
        }
        try:
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress, f, indent=2, ensure_ascii=False)
            self.logger.info(f"进度已保存到: {progress_file}")
        except Exception as e:
            self.logger.warning(f"保存进度文件失败: {e}", exc_info=True)

    def _check_atom_train_done(self):
        """检查 atom_train 是否已完成（模型文件是否存在）"""
        if any(self.atom_checkpoint_dir.glob('*.pth.tar')):
            return True
        for m in self.config_templates.get('atom_configs', []):
            out_dir = m.get('model_output_dir') or self.atom_checkpoint_dir
            out_dir = Path(out_dir) if not isinstance(out_dir, Path) else out_dir
            if (out_dir / f"{m.get('name', 'daily_m')}.best.pth.tar").exists():
                return True
        return False

    def _check_step_completed(self, step):
        """检查步骤是否已完成（输出文件是否存在）"""
        step_checks = {
            'downloader': lambda: (Path(self.raw_data_dir) / 'tradedays.txt').exists(),
            'usim': lambda: (self.usim_dir / 'BaseData' / 'close.npy').exists(),
            'rama_mine': lambda: any(self.rama_db_dir.glob('*.db')),
            'rama_dump': lambda: (self.features_daily_m_dir / 'features.npy').exists(),
            'rama_label': lambda: (self.features_daily_label_dir / 'label.npy').exists(),
            'atom_train': lambda: self._check_atom_train_done(),
            'atom_predict': lambda: list(self.predictions_dir.glob('**/*.csv')) != [],
            'holds': lambda: (self.holds_dir / 'hold_top.csv').exists(),
            'backtest': lambda: (getattr(self, 'backtest_output_dir', self.holds_dir) / 'backtest_summary.json').exists(),
            'trader': lambda: (self.log_dir / 'trader.log').exists(),
        }
        if step in step_checks:
            return step_checks[step]()
        return False

    def run(self, steps=None, resume=True):
        if steps is None:
            steps = [
                'downloader', 'usim', 'rama_mine', 'rama_dump', 'rama_label',
                'atom_train', 'atom_predict', 'holds', 'backtest', 'trader',
            ]

        step_map = {
            'downloader': self.step1_downloader,
            'usim': self.step2_usim,
            'rama_mine': self.step2_rama_mine,
            'rama_dump': self.step2_rama_dump,
            'rama_label': self.step3_rama_label,
            'atom_train': self.step4_atom_train,
            'atom_predict': self.step4_atom_predict,
            'holds': self.step5_holds,
            'backtest': self.step6_backtest,
            'trader': self.step7_trader,
        }

        if resume:
            progress = self._load_progress()
            completed_steps = set(progress.get('completed_steps', []))
            self.logger.info(f"已完成的步骤: {completed_steps}")
        else:
            completed_steps = set()

        executed_steps = []

        try:
            for step in steps:
                if step not in step_map:
                    self.logger.warning(f"未知步骤: {step}，跳过")
                    continue

                if resume and step in completed_steps:
                    self.logger.info(f"步骤 {step} 在进度文件中标记为已完成，检查输出文件...")
                    if self._check_step_completed(step):
                        self.logger.info(f"步骤 {step} 已完成（输出文件存在），跳过")
                        executed_steps.append(step)
                        continue
                    else:
                        self.logger.warning(f"步骤 {step} 标记为已完成，但输出文件不存在，将重新执行")
                        completed_steps.discard(step)

                self.logger.info(f"执行步骤: {step}")
                step_map[step]()
                executed_steps.append(step)

                if resume:
                    self._save_progress(executed_steps)
                    self.logger.info(f"步骤 {step} 执行完成，进度已保存")

            self.logger.info("=" * 70)
            self.logger.info("实验流程执行完成")
            self.logger.info("=" * 70)

            if resume:
                progress_file = self._get_progress_file()
                if progress_file.exists():
                    progress_file.unlink()
                    self.logger.info("所有步骤完成，已清除进度文件")

        except Exception as e:
            self.logger.error(f"流程执行失败: {e}", exc_info=True)
            if resume:
                self._save_progress(executed_steps)
                self.logger.info(f"已保存执行进度，下次可从步骤 {executed_steps[-1] if executed_steps else '开始'} 继续执行")
            raise


def load_config(config_path=None):
    if config_path is None:
        config_path = project_root / 'yamls' / 'script' / 'develop.yaml'
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = project_root / config_path

    config = {}
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.load(f, Loader=yaml.FullLoader) or {}
    return config


def main():
    parser = argparse.ArgumentParser(
        description='实验流程自动化脚本（develop pipeline）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python pipeline/develop.py --config resource/openclaw/yamls/develop.yaml
  python pipeline/develop.py --train-start-date 20230101 --train-end-date 20241231 \\
      --predict-start-date 20250101 --predict-end-date 20260228
        """,
    )
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--train-start-date', type=str, default=None)
    parser.add_argument('--train-end-date', type=str, default=None)
    parser.add_argument('--eval-start-date', type=str, default=None)
    parser.add_argument('--eval-end-date', type=str, default=None)
    parser.add_argument('--predict-start-date', type=str, default=None)
    parser.add_argument('--predict-end-date', type=str, default=None)
    parser.add_argument('--backdays', type=int, default=None)
    parser.add_argument('--base-dir', type=str, default=None)
    parser.add_argument('--steps', type=str, nargs='+', default=None)
    parser.add_argument('--no-resume', action='store_true', help='禁用断点续传')

    args = parser.parse_args()
    config = load_config(args.config)

    train_start = args.train_start_date or config.get('train_start_date')
    train_end = args.train_end_date or config.get('train_end_date')
    eval_start = args.eval_start_date or config.get('eval_start_date')
    eval_end = args.eval_end_date or config.get('eval_end_date')
    predict_start = args.predict_start_date or config.get('predict_start_date')
    predict_end = args.predict_end_date or config.get('predict_end_date')
    backdays = args.backdays if args.backdays is not None else config.get('backdays', 365)
    base_dir = args.base_dir or config.get('base_dir')
    resource_dir = config.get('resource_dir')
    steps = args.steps or config.get('steps')

    # 各模块 dir：优先从模块 section 的 dir 读取，其次从顶层 xxx_dir
    def _module_dir(mod, key):
        return config.get(mod, {}).get('dir') or config.get(key)

    raw_data_dir = _module_dir('downloader', 'raw_data_dir')
    usim_dir = _module_dir('usim', 'usim_dir')
    rama_dir = _module_dir('rama', 'rama_dir')
    atom_dir = _module_dir('atom', 'atom_dir')
    holds_dir = _module_dir('holds', 'holds_dir')
    backtest_dir = _module_dir('backtest', 'backtest_dir')
    trader_dir = _module_dir('trader', 'trader_dir')
    usim_raw_dir = config.get('usim_raw_dir')

    config_templates = None
    if any(k in config for k in ('downloader', 'usim', 'rama', 'atom', 'holds', 'backtest', 'trader')):
        config_templates = {
            k: config[k] for k in ('downloader', 'usim', 'rama', 'atom', 'holds', 'backtest', 'trader') if k in config
        }

    pipeline = DevelopPipeline(
        train_start_date=train_start,
        train_end_date=train_end,
        eval_start_date=eval_start,
        eval_end_date=eval_end,
        predict_start_date=predict_start,
        predict_end_date=predict_end,
        backdays=backdays,
        base_dir=base_dir,
        raw_data_dir=raw_data_dir,
        usim_dir=usim_dir,
        rama_dir=rama_dir,
        atom_dir=atom_dir,
        holds_dir=holds_dir,
        backtest_dir=backtest_dir,
        trader_dir=trader_dir,
        usim_raw_dir=usim_raw_dir,
        config_templates=config_templates,
        resource_dir=resource_dir,
    )
    pipeline.run(steps=steps, resume=not args.no_resume)


if __name__ == '__main__':
    main()
