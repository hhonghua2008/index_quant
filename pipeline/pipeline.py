#!/usr/bin/env python3
"""
每日数据流程自动化脚本
依次执行以下流程：
1. usim数据下载和转换
2. rama特征提取（daily_m）
3. rama标签提取（daily_label）
4. atom模型预测
5. holds（hold 生成）、backtest（回测）
    - 策略: TopkStrategy（weight_method）或 TopkDropoutStrategy（n_drop）
6. trader持仓分析

日期自动计算：
- end_date: 默认为前一个交易日的日期（因为pipeline上线后会在每天开盘前运行）
  * 使用tushare的trade_cal接口获取交易日历（不依赖usim的输出文件）
  * 如果tushare不可用，回退到使用udata_path（向后兼容）
- start_date: 
  * 如果未配置：默认为end_date的前一个月（自然月）的日期，usim流程则在此基础上再往前backdays个交易日
  * 如果已配置：usim后面的流程start_date = start_date，usim流程则在此基础上往前backdays个交易日

文件路径自动适配：
- 所有输出文件（除raw_data）按日期组织在 base_dir/YYYYMMDD/流程名/ 目录下
- 日志文件保存在 base_dir/YYYYMMDD/logs/ 目录下
- 配置文件保存在 base_dir/YYYYMMDD/yamls/ 目录下
- 后续流程自动读取上一个流程的输出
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

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(project_root))

from config.log_utils import get_logger
from config.env_utils import require_tushare_token


def date_to_int(date):
    """将日期对象转换为YYYYMMDD格式的整数"""
    return int(date.strftime('%Y%m%d'))


def int_to_date(date_int):
    """将YYYYMMDD格式的整数转换为日期对象"""
    date_str = str(date_int)
    return datetime.strptime(date_str, '%Y%m%d')


def is_trading_day_tushare(date_int=None):
    """
    使用tushare的trade_cal接口判断指定日期是否为A股交易日

    Args:
        date_int: 日期（YYYYMMDD格式的整数），如果为None则使用今天

    Returns:
        bool: 是否为交易日
    """
    try:
        import tushare as ts
    except ImportError:
        return False

    try:
        ts.set_token(require_tushare_token())
        pro = ts.pro_api()
    except Exception:
        return False

    if date_int is None:
        date_int = date_to_int(datetime.now())
    date_str = str(date_int)

    try:
        df = pro.trade_cal(exchange='', start_date=date_str, end_date=date_str)
        if df.empty:
            return False
        # 单日查询时 df 仅一行
        return bool(int(df.iloc[0]['is_open']) == 1)
    except Exception:
        return False


def get_previous_trading_day_tushare(date_int=None):
    """
    使用tushare的trade_cal接口获取前一个交易日

    Args:
        date_int: 基准日期（YYYYMMDD格式的整数），如果为None则使用今天

    Returns:
        int: 前一个交易日的日期（YYYYMMDD格式的整数）

    Raises:
        ValueError: 如果无法获取交易日历或找不到前一个交易日
    """
    try:
        import tushare as ts
    except ImportError:
        raise ImportError("tushare module is required. Please install it with: pip install tushare")
    
    try:
        ts.set_token(require_tushare_token())
        pro = ts.pro_api()
    except Exception as e:
        raise ValueError(f"Failed to initialize tushare pro API: {e}")
    
    # 确定查询日期范围
    if date_int is None:
        date_int = date_to_int(datetime.now())
    
    # 转换为字符串格式（YYYYMMDD）
    date_str = str(date_int)
    
    # 查询最近3个月的数据（确保能找到前一个交易日）
    end_date = date_str
    start_dt = int_to_date(date_int) - timedelta(days=90)
    start_date = start_dt.strftime('%Y%m%d')
    
    try:
        # 获取交易日历
        df = pro.trade_cal(exchange='', start_date=start_date, end_date=end_date)
        
        if df.empty:
            raise ValueError(f"No trading calendar data retrieved for date range {start_date} to {end_date}")
        
        # 过滤出开市的日子
        open_days = df[df.is_open == 1]['cal_date'].tolist()
        
        if not open_days:
            raise ValueError(f"No trading days found in date range {start_date} to {end_date}")
        
        # 找到date_int之前的最后一个交易日
        open_days_int = [int(d) for d in open_days]
        previous_trading_days = [d for d in open_days_int if d < date_int]
        
        if not previous_trading_days:
            raise ValueError(f"No previous trading day found before {date_int}")
        
        return max(previous_trading_days)  # 返回最大的（最近的）交易日
        
    except Exception as e:
        raise ValueError(f"Failed to get previous trading day using tushare: {e}")


def get_offset_trading_date(date_int, udata_path=None, offset=0, use_tushare=True):
    """
    计算往前或往后N个交易日
    
    Args:
        date_int: 基准日期（YYYYMMDD格式的整数）
        udata_path: 交易日历数据路径（包含dates.npy文件），如果为None且use_tushare=True则使用tushare
        offset: 偏移量，负数表示往前，正数表示往后（默认0，表示当前日期）
        use_tushare: 如果udata_path不可用，是否使用tushare接口（默认True）
    
    Returns:
        int: 目标交易日的日期（YYYYMMDD格式的整数）
    
    Raises:
        ValueError: 如果无法获取交易日历
    """
    # 优先使用tushare（如果use_tushare=True）
    if use_tushare and (udata_path is None or not os.path.exists(udata_path)):
        try:
            # 使用tushare获取交易日历
            import tushare as ts
            
            ts.set_token(require_tushare_token())
            pro = ts.pro_api()
            
            # 查询足够长的日期范围以确保能找到目标交易日
            date_str = str(date_int)
            start_dt = int_to_date(date_int) - timedelta(days=max(365, abs(offset) * 3))
            start_date = start_dt.strftime('%Y%m%d')
            end_dt = int_to_date(date_int) + timedelta(days=max(30, abs(offset) * 3))
            end_date = end_dt.strftime('%Y%m%d')
            
            # 获取交易日历
            df = pro.trade_cal(exchange='', start_date=start_date, end_date=end_date)
            
            if df.empty:
                raise ValueError(f"No trading calendar data retrieved")
            
            # 过滤出开市的日子
            open_days = df[df.is_open == 1]['cal_date'].tolist()
            open_days_int = sorted([int(d) for d in open_days])
            
            # 找到基准日期在交易日历中的位置
            date_index = len([d for d in open_days_int if d < date_int])
            
            # 计算目标索引
            target_index = date_index + offset
            
            # 检查索引是否有效
            if target_index < 0:
                raise ValueError(f"Cannot go back {abs(offset)} trading days from {date_int}: not enough trading days")
            if target_index >= len(open_days_int):
                raise ValueError(f"Cannot go forward {offset} trading days from {date_int}: not enough trading days")
            
            return int(open_days_int[target_index])
            
        except ImportError:
            warnings.warn("tushare module not available, falling back to udata_path")
        except Exception as e:
            warnings.warn(f"Failed to use tushare for trading calendar: {e}, falling back to udata_path")
    
    # 回退到使用udata_path
    if udata_path is None:
        raise ValueError("udata_path is required when tushare is not available")
    
    try:
        from pearson.utils.UsimUniverse import UsimTradingDays
        trading_days_obj = UsimTradingDays(udata_path, name='univequity')
        trading_days_obj.load()
        trading_days = trading_days_obj.days  # numpy array of integers
        
        # 找到基准日期在交易日历中的位置
        date_index = len(trading_days[trading_days < date_int])
        
        # 计算目标索引
        target_index = date_index + offset
        
        # 检查索引是否有效
        if target_index < 0:
            raise ValueError(f"Cannot go back {abs(offset)} trading days from {date_int}: not enough trading days")
        if target_index >= len(trading_days):
            raise ValueError(f"Cannot go forward {offset} trading days from {date_int}: not enough trading days")
        
        return int(trading_days[target_index])
    except ImportError:
        raise ImportError("pearson module is required to calculate offset trading date")
    except Exception as e:
        raise ValueError(f"Failed to calculate offset trading date: {e}")


def calculate_dates(end_date=None, start_date=None, backdays=365, udata_path=None):
    """
    计算日期范围
    
    Args:
        end_date: 结束日期（YYYYMMDD格式的整数），如果为None则自动计算前一个交易日
        start_date: 开始日期（YYYYMMDD格式的整数），如果为None则自动计算为end_date的前一个自然月
        backdays: USIM流程需要的历史数据天数（默认365天，此参数在此函数中不使用，仅用于文档说明）
        udata_path: 交易日历数据路径（包含dates.npy文件），用于计算前一个交易日（可选，优先使用tushare）
    
    Returns:
        (start_date, end_date) 元组，都是YYYYMMDD格式的整数
        - end_date默认为前一个交易日（使用tushare接口）
        - start_date默认为end_date的前一个自然月的日期
        - 如果start_date已指定，返回指定的start_date（其他流程使用）
        - USIM流程的start_date会在DailyPipeline中单独计算
    """
    # 如果end_date为None，尝试计算前一个交易日（优先使用tushare）
    if end_date is None:
        try:
            end_date = get_previous_trading_day_tushare()
        except Exception as e:
            # 如果tushare失败，尝试使用udata_path（向后兼容）
            if udata_path is not None:
                try:
                    from pearson.utils.UsimUniverse import UsimTradingDays
                    trading_days_obj = UsimTradingDays(udata_path, name='univequity')
                    trading_days_obj.load()
                    trading_days = trading_days_obj.days  # numpy array of integers
                    
                    # 找到今天之前的最后一个交易日
                    today_int = date_to_int(datetime.now())
                    previous_trading_days = trading_days[trading_days < today_int]
                    if len(previous_trading_days) > 0:
                        end_date = int(previous_trading_days[-1])  # 最后一个（最大的）
                    else:
                        # 如果没有找到上一个交易日，回退到使用今天
                        end_date = today_int
                except Exception as e2:
                    warnings.warn(f"无法计算前一个交易日（tushare: {e}, udata_path: {e2}），将使用今天作为end_date")
                    end_date = date_to_int(datetime.now())
            else:
                # 如果都没有可用，回退到使用今天
                warnings.warn(f"无法计算前一个交易日（{e}），将使用今天作为end_date")
                end_date = date_to_int(datetime.now())
    else:
        if isinstance(end_date, str):
            end_date = int(end_date)
    
    # 如果start_date为None，计算end_date的前一个自然月的日期
    if start_date is None:
        end_dt = int_to_date(end_date)
        # 计算前一个自然月：先尝试创建前一个月的同一天，如果日期不存在则取该月最后一天
        try:
            if end_dt.month == 1:
                # 如果是一月，前一个月是上一年的12月
                start_dt = datetime(end_dt.year - 1, 12, end_dt.day)
            else:
                # 否则，前一个月是当前年的上一个月
                start_dt = datetime(end_dt.year, end_dt.month - 1, end_dt.day)
        except ValueError:
            # 如果日期不存在（如2月30日），取上个月的最后一天
            # 使用当前月第一天减去一天来获取上个月的最后一天
            if end_dt.month == 1:
                # 如果是一月，上个月是上一年的12月
                start_dt = datetime(end_dt.year - 1, 12, 31)
            else:
                # 使用当前月第一天减去一天来获取上个月的最后一天
                first_day_current_month = datetime(end_dt.year, end_dt.month, 1)
                start_dt = first_day_current_month - timedelta(days=1)
        
        start_date = date_to_int(start_dt)
    else:
        if isinstance(start_date, str):
            start_date = int(start_date)
        # 如果指定了start_date，其他流程使用指定的start_date
        # USIM流程会在DailyPipeline中计算：start_date - backdays
    
    return start_date, end_date


def update_yaml_config(config_path, updates, output_path=None):
    """
    更新YAML配置文件
    
    Args:
        config_path: 原始配置文件路径
        updates: 要更新的键值对字典，支持嵌套路径（用.分隔）
                  对于列表索引，使用数字作为键（如 'subdataset_list.0.label.data_path'）
        output_path: 输出文件路径，如果为None则覆盖原文件
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # 应用更新
    for key_path, value in updates.items():
        keys = key_path.split('.')
        target = config
        
        # 遍历路径，处理列表索引
        for i, key in enumerate(keys[:-1]):
            # 检查是否是数字（列表索引）
            if key.isdigit():
                idx = int(key)
                if not isinstance(target, list):
                    raise ValueError(f"Cannot access list index {idx} in path {key_path}: target is not a list")
                if idx >= len(target):
                    raise ValueError(f"List index {idx} out of range in path {key_path} (list length: {len(target)})")
                target = target[idx]
            else:
                if key not in target:
                    # 如果下一个键是数字，创建列表；否则创建字典
                    if i + 1 < len(keys) - 1 and keys[i + 1].isdigit():
                        target[key] = []
                    else:
                        target[key] = {}
                elif isinstance(target[key], dict) and i + 1 < len(keys) - 1 and keys[i + 1].isdigit():
                    # 如果下一个键是数字但当前值是字典，需要转换为列表
                    # 这种情况不应该发生，但为了安全起见，我们跳过
                    pass
                target = target[key]
        
        # 设置最终值
        final_key = keys[-1]
        if final_key.isdigit():
            idx = int(final_key)
            if not isinstance(target, list):
                raise ValueError(f"Cannot set list index {idx} in path {key_path}: target is not a list")
            while len(target) <= idx:
                target.append({})
            target[idx] = value
        else:
            if not isinstance(target, dict):
                raise ValueError(f"Cannot set key '{final_key}' in path {key_path}: target is not a dict")
            target[final_key] = value
    
    # 保存更新后的配置
    output_file = output_path if output_path else config_path
    with open(output_file, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    return output_file


def run_command(cmd, logger, cwd=None):
    """
    执行命令并记录日志（跨平台：Linux/Windows）
    
    Args:
        cmd: 命令列表或字符串
        logger: 日志记录器
        cwd: 工作目录
    """
    if isinstance(cmd, str):
        cmd = cmd.split()
    # 使用 sys.executable 确保跨平台正确调用 Python
    if len(cmd) > 0 and cmd[0] == 'python':
        cmd = [sys.executable] + cmd[1:]
    
    logger.info(f"执行命令: {' '.join(str(c) for c in cmd)}")
    logger.info(f"工作目录: {cwd if cwd else os.getcwd()}")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd or project_root,
            check=True,
            capture_output=True,
            text=True
        )
        logger.info(f"命令执行成功")
        if result.stdout:
            logger.debug(f"标准输出:\n{result.stdout}")
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"命令执行失败: {e}")
        logger.error(f"返回码: {e.returncode}")
        if e.stdout:
            logger.error(f"标准输出:\n{e.stdout}")
        if e.stderr:
            logger.error(f"错误输出:\n{e.stderr}")
        raise


class DailyPipeline:
    """每日数据流程管理器"""
    
    def __init__(self, end_date=None, start_date=None, backdays=365, base_dir=None,
                 raw_data_dir=None, usim_dir=None, rama_dir=None,
                 atom_dir=None, holds_dir=None, backtest_dir=None,
                 predictions_dir=None, service_dir=None, trader_dir=None,
                 atom_model_path=None, config_templates=None, resource_dir=None, logger=None):
        """
        初始化流程管理器
        
        Args:
            end_date: 结束日期（YYYYMMDD格式的整数），如果为None则默认为前一个交易日的日期（因为pipeline上线后会在每天开盘前运行）
            start_date: 开始日期（YYYYMMDD格式的整数），如果为None则默认为end_date的前一个月（自然月）的日期
            backdays: USIM流程需要的历史数据天数（默认365天，基于交易日计算）
            base_dir: 基础输出目录，如果为None则使用./run_dir/offline
            atom_model_path: ATOM预测时使用的模型路径（向后兼容，单个模型）
            config_templates: 各流程的配置文件模板路径字典，支持多配置格式
            resource_dir: 资源目录（如 resource/huatai），配置中 template 指 yamls 下文件名，model_path 指 models 下文件名
            logger: 日志记录器，如果为None则自动创建
        
        日期计算逻辑：
        - end_date默认为前一个交易日的日期（如果udata_path可用）
        - 如果start_date未配置：
          * usim后面的流程（rama、atom等）的start_date = end_date的前一个月（自然月）的日期
          * usim流程的start_date = (end_date的前一个月日期) - backdays个交易日
        - 如果start_date已配置：
          * usim后面的流程的start_date = start_date
          * usim流程的start_date = start_date - backdays个交易日
        """
        self.backdays = backdays
        self.resource_dir = resource_dir  # 如 resource/huatai，用于解析 template/model_path 等相对路径
        
        # 尝试获取udata_path（用于计算上一个交易日）
        # 先设置基本的路径结构以便查找udata_path
        if base_dir is None:
            temp_base_dir = project_root / 'run_dir' / 'offline'
        else:
            base_dir_path = Path(base_dir)
            if base_dir_path.is_absolute():
                temp_base_dir = base_dir_path
            else:
                temp_base_dir = project_root / base_dir_path
        
        # 计算临时end_date用于查找可能的udata_path
        temp_end_date = end_date
        if temp_end_date is None:
            temp_end_date = date_to_int(datetime.now())
        elif isinstance(temp_end_date, str):
            temp_end_date = int(temp_end_date)
        
        temp_date_str = str(temp_end_date)
        temp_date_dir = temp_base_dir / temp_date_str
        temp_usim_dir = temp_date_dir / 'usim'
        
        # 尝试从可能的路径获取udata_path（用于计算交易日）
        udata_path = None
        # 优先从之前的日期目录获取（查找最近的一个包含dates.npy的目录）
        if temp_base_dir.exists():
            for prev_date_dir in sorted(temp_base_dir.glob('*/usim'), reverse=True):
                prev_dates_file = prev_date_dir / 'dates.npy'
                if prev_dates_file.exists():
                    udata_path = str(prev_date_dir)
                    break
        # 如果之前的目录都没有，尝试从当前日期的usim目录获取
        if udata_path is None:
            dates_file = temp_usim_dir / 'dates.npy'
            if dates_file.exists():
                udata_path = str(temp_usim_dir)
        
        # 保存udata_path以便后续使用
        self.udata_path = udata_path
        
        # 调用calculate_dates，如果end_date为None且udata_path可用，会自动计算前一个交易日；如果start_date为None，会自动计算end_date的前一个自然月
        self.start_date, self.end_date = calculate_dates(end_date, start_date, backdays, udata_path=udata_path)
        
        # 计算USIM流程的start_date（基于交易日）
        # 逻辑：
        # - 如果start_date为None: 其他流程的start_date = end_date的前一个月（自然月），usim的start_date = (end_date的前一个月日期) - backdays个交易日
        # - 如果start_date已指定: 其他流程的start_date = start_date，usim的start_date = start_date - backdays个交易日
        try:
            # 使用交易日计算：往前backdays个交易日（优先使用tushare）
            # self.start_date已经是正确的值（前一个自然月或指定的start_date）
            self.usim_start_date = get_offset_trading_date(self.start_date, udata_path, offset=-backdays, use_tushare=True)
        except (ValueError, ImportError) as e:
            # 如果计算失败，回退到使用日历天数
            warnings.warn(f"无法基于交易日计算usim_start_date（{e}），将使用日历天数")
            start_dt = int_to_date(self.start_date)
            usim_start_dt = start_dt - timedelta(days=backdays)
            self.usim_start_date = date_to_int(usim_start_dt)
        
        self.date_str = str(self.end_date)
        
        if base_dir is None:
            self.base_dir = project_root / 'run_dir' / 'offline'
        else:
            # 处理相对路径和绝对路径
            base_dir_path = Path(base_dir)
            if base_dir_path.is_absolute():
                self.base_dir = base_dir_path
            else:
                self.base_dir = project_root / base_dir_path
        
        # ATOM模型路径（向后兼容，单个模型）
        if atom_model_path is None:
            self.atom_model_path = project_root / 'output' / 'checkpoint' / 'daily_m.best.pth.tar'
        else:
            atom_model_path_obj = Path(atom_model_path)
            if atom_model_path_obj.is_absolute():
                self.atom_model_path = atom_model_path_obj
            else:
                self.atom_model_path = project_root / atom_model_path_obj
        
        # 各模块数据目录：优先从模块 section 的 dir，未配置则默认用 base_dir 下的子目录
        def _resolve(val, default):
            if val is None:
                return default
            p = Path(val)
            return p if p.is_absolute() else project_root / p

        self.date_dir = self.base_dir / self.date_str
        self.raw_data_dir = _resolve(raw_data_dir, self.base_dir / 'raw_data')
        self.usim_dir = _resolve(usim_dir, self.date_dir / 'usim')
        self.rama_db_dir = _resolve(rama_dir, self.date_dir / 'rama')
        self.features_daily_label_dir = self.date_dir / 'features' / 'daily_label'
        self.features_daily_m_dir = self.date_dir / 'features' / 'daily_m'
        self.predictions_dir = _resolve(predictions_dir, self.date_dir / 'predictions')
        _atom_dir = _resolve(atom_dir, self.date_dir / 'atom')
        self.atom_checkpoint_dir = _atom_dir / 'checkpoint'
        self.holds_dir = _resolve(holds_dir, self.date_dir / 'holds')
        self.backtest_output_dir = _resolve(backtest_dir, self.holds_dir)
        self.service_dir = _resolve(service_dir, self.date_dir / 'service')
        self.trader_dir = _resolve(trader_dir, self.date_dir / 'trader')
        
        # 日志目录（放到base_dir/date/下）
        self.log_dir = self.date_dir / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 配置文件目录（放到base_dir/date/yamls/下）
        self.config_dir = self.date_dir / 'yamls'
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # 配置文件模板路径
        # 支持新的模块化配置结构，同时保持向后兼容
        # holds：hold 生成 + 回测
        if config_templates is None:
            # 默认配置（新结构）
            self.config_templates = {
                'downloader': project_root / 'yamls' / 'downloader' / 'downloader.yaml',
                'usim': project_root / 'yamls' / 'usim' / 'usim.yaml',
                'rama_daily_label': project_root / 'yamls' / 'rama' / 'dump_label.yaml',
                'holds': project_root / 'yamls' / 'holds' / 'holds.yaml',
                'backtest': project_root / 'yamls' / 'backtest' / 'backtest.yaml',
                'trader': project_root / 'yamls' / 'trader' / 'trader.yaml',
                # 向后兼容：保留旧的单个配置
                'rama_daily_m': project_root / 'yamls' / 'rama' / 'dump_daily_m.yaml',
                'atom_predict': project_root / 'yamls' / 'atom' / 'daily_m.yaml',
                # 多配置支持
                'rama_configs': [
                    {
                        'name': 'daily_m',
                        'template': project_root / 'yamls' / 'rama' / 'dump_daily_m.yaml',
                        'output_dir': 'features/daily_m'
                    },
                    {
                        'name': 'daily_m_finance',
                        'template': project_root / 'yamls' / 'rama' / 'dump_daily_m_finance.yaml',
                        'output_dir': 'features/daily_m_finance'
                    }
                ],
                'atom_configs': [
                    {
                        'name': 'daily_m',
                        'template': project_root / 'yamls' / 'atom' / 'daily_m.yaml',
                        'model_path': project_root / 'resource' / 'huatai' / 'models' / 'daily_m.best.pth.tar',
                        'output_dir': 'predictions/pred_daily_m',
                        'csv_name': 'daily_m.csv',
                        'feature_name': 'fea_daily_m',
                        'feature_dir': 'features/daily_m'
                    },
                    {
                        'name': 'daily_m_finance',
                        'template': project_root / 'yamls' / 'atom' / 'daily_m_finance.yaml',
                        'model_path': project_root / 'resource' / 'huatai' / 'models' / 'daily_m_finance.best.pth.tar',
                        'output_dir': 'predictions/pred_daily_m_finance',
                        'csv_name': 'daily_m_finance.csv',
                        'feature_name': 'fea_daily_m_finance',
                        'feature_dir': 'features/daily_m_finance'
                    }
                ]
            }
            # holds：pred_signals 与 atom output_dir/csv_name 一致
            self.holds_options = {
                'strategy': 'TopkDropoutStrategy',
                'pred_signals': [
                    {'file': 'predictions/pred_daily_m/daily_m.csv', 'weight': 0.5},
                    {'file': 'predictions/pred_daily_m_finance/daily_m_finance.csv', 'weight': 0.5}
                ],
                'topk': 20,
                'n_drop': 5,
                'weight_method': 'equal',
            }
            self.backtest_options = {}
        else:
            # 处理配置：支持新结构（模块化）和旧结构（扁平化）
            self.config_templates = {}
            
            # 检查是否是新结构（模块化）
            if isinstance(config_templates, dict):
                # 新结构：模块化配置
                if 'downloader' in config_templates:
                    dl_config = config_templates.get('downloader', {})
                    if isinstance(dl_config, dict) and 'template' in dl_config:
                        self.config_templates['downloader'] = self._process_path(dl_config['template'], project_root)
                    elif isinstance(dl_config, str):
                        self.config_templates['downloader'] = self._process_path(dl_config, project_root)
                else:
                    self.config_templates['downloader'] = project_root / 'yamls' / 'downloader' / 'downloader.yaml'

                if 'usim' in config_templates:
                    # 新结构
                    usim_config = config_templates.get('usim', {})
                    if isinstance(usim_config, dict) and 'template' in usim_config:
                        self.config_templates['usim'] = self._process_path(usim_config['template'], project_root)
                    elif isinstance(usim_config, str):
                        self.config_templates['usim'] = self._process_path(usim_config, project_root)
                    
                    rama_config = config_templates.get('rama', {})
                    if isinstance(rama_config, dict):
                        # 支持新字段名 label 和旧字段名 daily_label（向后兼容）
                        label_key = 'label' if 'label' in rama_config else 'daily_label'
                        if label_key in rama_config:
                            label_config = rama_config[label_key]
                            if isinstance(label_config, dict) and 'template' in label_config:
                                self.config_templates['rama_daily_label'] = self._process_path(label_config['template'], project_root)
                            elif isinstance(label_config, str):
                                self.config_templates['rama_daily_label'] = self._process_path(label_config, project_root)
                        
                        # 支持新字段名 features 和旧字段名 configs（向后兼容）
                        features_key = 'features' if 'features' in rama_config else 'configs'
                        if features_key in rama_config:
                            self.config_templates['rama_configs'] = self._process_config_list(
                                rama_config[features_key], project_root, ['template']
                            )
                    
                    atom_config = config_templates.get('atom', {})
                    if isinstance(atom_config, dict):
                        # 支持新字段名 models 和旧字段名 configs（向后兼容）
                        models_key = 'models' if 'models' in atom_config else 'configs'
                        if models_key in atom_config:
                            self.config_templates['atom_configs'] = self._process_config_list(
                                atom_config[models_key], project_root,
                                ['template', 'model_path'],
                                path_base={'template': 'yamls', 'model_path': 'models'}
                            )
                    
                    # holds 配置
                    holds_config = config_templates.get('holds', {})
                    if isinstance(holds_config, dict) and 'template' in holds_config:
                        self.config_templates['holds'] = self._process_path(holds_config['template'], project_root)
                    elif isinstance(holds_config, str):
                        self.config_templates['holds'] = self._process_path(holds_config, project_root)
                    self.holds_options = dict(holds_config) if isinstance(holds_config, dict) else {}
                    self.holds_options.pop('template', None)

                    # backtest 配置
                    backtest_config = config_templates.get('backtest', {})
                    if isinstance(backtest_config, dict) and 'template' in backtest_config:
                        self.config_templates['backtest'] = self._process_path(backtest_config['template'], project_root)
                    elif isinstance(backtest_config, str):
                        self.config_templates['backtest'] = self._process_path(backtest_config, project_root)
                    self.backtest_options = dict(backtest_config) if isinstance(backtest_config, dict) else {}
                    self.backtest_options.pop('template', None)

                    # trader配置
                    trader_config = config_templates.get('trader', {})
                    if isinstance(trader_config, dict) and 'template' in trader_config:
                        self.config_templates['trader'] = self._process_path(trader_config['template'], project_root)
                    elif isinstance(trader_config, str):
                        self.config_templates['trader'] = self._process_path(trader_config, project_root)
                    
                else:
                    # 旧结构：扁平化配置（向后兼容）
                    for key, value in config_templates.items():
                        if key in ['rama_configs', 'atom_configs']:
                            path_base = {'template': 'yamls', 'model_path': 'models'} if key == 'atom_configs' else {}
                            self.config_templates[key] = self._process_config_list(
                                value, project_root, ['template', 'model_path'], path_base
                            )
                        elif key == 'trader':
                            if isinstance(value, dict) and 'template' in value:
                                self.config_templates[key] = self._process_path(value['template'], project_root)
                            else:
                                self.config_templates[key] = self._process_path(value, project_root)
                        elif key == 'backtest':
                            pass  # 已废弃，使用 holds
                        else:
                            self.config_templates[key] = self._process_path(value, project_root)
            
            if not hasattr(self, 'holds_options'):
                self.holds_options = {}
            if not hasattr(self, 'backtest_options'):
                self.backtest_options = {}
            # 若 holds 未配置 pred_signals，从 atom 配置推导（atom 输出 output_dir/csv_name）
            if not self.holds_options.get('pred_signals') and self.config_templates.get('atom_configs'):
                atom_configs = self.config_templates['atom_configs']
                self.holds_options['pred_signals'] = []
                for m in atom_configs:
                    out_dir = m.get('output_dir', f"predictions/pred_{m.get('name', 'daily_m')}")
                    csv_name = m.get('csv_name', f"{m.get('name', 'daily_m')}.csv")
                    self.holds_options['pred_signals'].append({
                        'file': f"{out_dir}/{csv_name}",
                        'weight': 1.0,
                    })
        
        # 初始化logger（必须在所有需要使用logger的地方之前）
        if logger is None:
            log_file = self.log_dir / 'daily_pipeline.log'
            self.logger = get_logger(str(log_file))
        else:
            self.logger = logger
        
        self.logger.info("=" * 70)
        self.logger.info("每日数据流程初始化")
        self.logger.info("=" * 70)
        self.logger.info(f"USIM开始日期: {self.usim_start_date}")
        self.logger.info(f"其他流程开始日期: {self.start_date}")
        self.logger.info(f"结束日期: {self.end_date}")
        self.logger.info(f"历史数据天数(backdays): {self.backdays}")
        self.logger.info(f"日期字符串: {self.date_str}")
        self.logger.info(f"基础目录: {self.base_dir}")
        self.logger.info(f"ATOM模型路径: {self.atom_model_path}")
        self.logger.info(f"resource_dir: {self.resource_dir}")
        self.logger.info(f"日期目录: {self.date_dir}")
        self.logger.info(f"原始数据目录: {self.raw_data_dir}")
        self.logger.info(f"USIM输出目录: {self.usim_dir}")
        self.logger.info(f"特征目录(daily_m): {self.features_daily_m_dir}")
        self.logger.info(f"标签目录(daily_label): {self.features_daily_label_dir}")
        self.logger.info(f"RAMA数据库目录: {self.rama_db_dir}")
        self.logger.info(f"预测输出目录: {self.predictions_dir}")
        self.logger.info(f"Hold 输出目录: {self.holds_dir}")
        self.logger.info(f"日志目录: {self.log_dir}")
        self.logger.info(f"配置文件目录: {self.config_dir}")
        self.logger.info("=" * 70)
    
    def _process_path(self, path, project_root, base='yamls'):
        """
        处理路径，支持相对路径和绝对路径。
        当 resource_dir 已设置时：
        - 简单文件名（不含 /）：解析为 resource_dir/base/path
        - models/xxx 或 ./models/xxx（base='models' 时）：解析为 resource_dir/models/xxx
        - run_dir/.../checkpoint/xxx.best.pth.tar（base='models' 时）：pipeline 预测用 resource 下模型，解析为 resource_dir/models/xxx
        """
        path_str = str(path).strip()
        path_obj = Path(path)
        if path_obj.is_absolute():
            return path_obj
        if self.resource_dir:
            # 简单文件名：resource_dir/base/path
            if '/' not in path_str:
                return project_root / self.resource_dir / base / path_str
            # models/xxx 或 ./models/xxx：解析为 resource_dir/models/xxx
            if base == 'models' and (path_str.startswith('models/') or path_str.startswith('./models/')):
                name = path_str.split('/')[-1]
                return project_root / self.resource_dir / 'models' / name
            # run_dir/.../checkpoint/xxx 或 ./run_dir/.../checkpoint/xxx：pipeline 预测用 resource 下模型
            if base == 'models' and ('checkpoint' in path_str or 'run_dir' in path_str) and path_str.endswith('.best.pth.tar'):
                name = path_str.split('/')[-1]
                return project_root / self.resource_dir / 'models' / name
        return project_root / path_obj
    
    def _process_config_list(self, config_list, project_root, path_keys, path_base=None):
        """
        处理配置列表，转换路径。
        path_base: 可选，dict 如 {'template': 'yamls', 'model_path': 'models'}，指定各 key 的 base
        """
        path_base = path_base or {}
        processed_list = []
        for config_item in config_list:
            processed_item = {}
            for k, v in config_item.items():
                if k in path_keys:
                    base = path_base.get(k, 'yamls')
                    processed_item[k] = self._process_path(v, project_root, base=base)
                else:
                    processed_item[k] = v
            processed_list.append(processed_item)
        return processed_list
    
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
            'end_date': self.end_date,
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

    def step1_usim(self):
        """步骤1b: USIM 转换（raw_data -> usim 格式，增量模式）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤1b: USIM 转换")
        self.logger.info("=" * 70)

        temp_config = self.config_dir / 'usim.yaml'
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        updates = {
            'raw_data_path': str(self.raw_data_dir),
            'start_date': self.usim_start_date,
            'end_date': self.end_date,
            'upath': upath,
            'incremental_transform': True,
        }
        update_yaml_config(self.config_templates['usim'], updates, temp_config)

        log_file = self.log_dir / 'usim.log'
        run_command(
            ['python', 'usim/run.py', '-c', str(temp_config), '--log', str(log_file)],
            self.logger,
        )
        self.logger.info("步骤1b完成: USIM 转换")
        return temp_config
    
    def step2_rama_features(self):
        """步骤2: 执行rama特征提取（支持多个配置）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤2: RAMA特征提取（多配置）")
        self.logger.info("=" * 70)
        
        # 确保目录存在
        self.rama_db_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取rama配置列表
        rama_configs = self.config_templates.get('rama_configs', [])
        
        # 向后兼容：如果没有rama_configs，使用旧的单个配置
        if not rama_configs and 'rama_daily_m' in self.config_templates:
            rama_configs = [{
                'name': 'daily_m',
                'template': self.config_templates['rama_daily_m'],
                'output_dir': 'features/daily_m'
            }]
        
        if not rama_configs:
            raise ValueError("未找到rama配置，请在config_templates中配置rama_configs或rama_daily_m")
        
        temp_configs = []
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        
        for rama_config in rama_configs:
            config_name = rama_config['name']
            template_path = rama_config['template']
            output_dir = rama_config.get('output_dir', f"features/{config_name}")
            
            self.logger.info(f"处理RAMA配置: {config_name}")
            
            # 创建输出目录
            feature_dir = self.date_dir / output_dir
            feature_dir.mkdir(parents=True, exist_ok=True)
            
            # 创建临时配置文件
            temp_config = self.config_dir / f'dump_{config_name}.yaml'
            
            # 更新配置
            updates = {
                'data.upath': upath,
                'data.start_date': self.start_date,
                'data.end_date': self.end_date,
                'path': str(feature_dir / 'features.npy')
            }
            
            update_yaml_config(
                template_path,
                updates,
                temp_config
            )
            
            # 执行命令
            log_file = self.log_dir / f'rama_{config_name}.log'
            cmd = [
                'python', 'main_rama.py',
                str(temp_config),
                '--runner', 'DumpRunner',
                '--log', str(log_file),
                '--log-level', 'DEBUG'
            ]
            
            run_command(cmd, self.logger)
            self.logger.info(f"RAMA配置 {config_name} 完成")
            temp_configs.append(temp_config)
        
        self.logger.info("步骤2完成: RAMA特征提取（所有配置）")
        return temp_configs
    
    def step2_rama_daily_m(self):
        """步骤2: 执行rama特征提取（daily_m）- 向后兼容方法"""
        return self.step2_rama_features()
    
    def _run_rama_steps(self):
        """执行rama的所有步骤（特征提取和标签提取）"""
        configs = []
        # 执行特征提取
        configs.extend(self.step2_rama_features())
        # 执行标签提取
        configs.append(self.step3_rama_daily_label())
        return configs
    
    def step3_rama_daily_label(self):
        """步骤3: 执行rama标签提取（daily_label）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤3: RAMA标签提取 (daily_label)")
        self.logger.info("=" * 70)
        
        # 创建临时配置文件（保存到按日期命名的目录）
        temp_config = self.config_dir / 'dump_label.yaml'
        
        # 确保目录存在
        self.features_daily_label_dir.mkdir(parents=True, exist_ok=True)
        
        # 更新配置 - 跨平台路径
        upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
        updates = {
            'data.upath': upath,
            'data.start_date': self.start_date,
            'data.end_date': self.end_date,
            'path': str(self.features_daily_label_dir / 'label.npy')
        }
        
        update_yaml_config(
            self.config_templates['rama_daily_label'],
            updates,
            temp_config
        )
        
        # 执行命令
        log_file = self.log_dir / 'rama_daily_label.log'
        cmd = [
            'python', 'main_rama.py',
            str(temp_config),
            '--runner', 'DumpRunner',
            '--log', str(log_file),
            '--log-level', 'DEBUG'
        ]
        
        run_command(cmd, self.logger)
        self.logger.info("步骤3完成: RAMA标签提取 (daily_label)")
        
        return temp_config
    
    def step4_atom_predict(self):
        """步骤4: 执行atom模型预测（支持多个配置）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤4: ATOM模型预测（多配置）")
        self.logger.info("=" * 70)
        
        # 确保目录存在
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取atom配置列表
        atom_configs = self.config_templates.get('atom_configs', [])
        
        # 向后兼容：如果没有atom_configs，使用旧的单个配置
        if not atom_configs and 'atom_predict' in self.config_templates:
            atom_configs = [{
                'name': 'daily_m',
                'template': self.config_templates['atom_predict'],
                'model_path': self.atom_model_path,
                'output_dir': 'predictions/pred_daily_m',
                'csv_name': 'daily_m.csv',
                'feature_name': 'fea_daily_m',
                'feature_dir': 'features/daily_m'
            }]
        
        if not atom_configs:
            raise ValueError("未找到atom配置，请在config_templates中配置atom_configs或atom_predict")
        
        # 读取metadata.json获取数据文件的实际日期列表（所有配置共享）
        metadata_file = self.features_daily_label_dir / 'metadata.json'
        predict_start_date = self.start_date
        predict_end_date = self.end_date
        
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                dates = metadata.get('dates', [])
                if dates and len(dates) > 0:
                    actual_first_date = dates[0]
                    actual_last_date = dates[-1]
                    self.logger.info(f"数据文件实际日期范围（从dates列表）: {actual_first_date} 到 {actual_last_date} (共{len(dates)}个交易日)")
                    predict_start_date = actual_first_date
                    predict_end_date = actual_last_date
                    self.logger.info(f"将使用实际日期范围: {predict_start_date} 到 {predict_end_date}")
                else:
                    date_range = metadata.get('data_file_date_range', {})
                    data_file_start_date = date_range.get('start_date')
                    data_file_end_date = date_range.get('end_date')
                    
                    if data_file_start_date and data_file_end_date:
                        self.logger.info(f"数据文件日期范围（从data_file_date_range）: {data_file_start_date} 到 {data_file_end_date}")
                        if self.start_date < data_file_start_date or self.end_date > data_file_end_date:
                            self.logger.warning(f"配置的日期范围 ({self.start_date} 到 {self.end_date}) 超出数据文件日期范围")
                            predict_start_date = max(self.start_date, data_file_start_date)
                            predict_end_date = min(self.end_date, data_file_end_date)
            except Exception as e:
                self.logger.warning(f"读取 metadata.json 失败: {e}，使用配置的日期")
        
        # 读取label文件的shape（所有配置共享）
        label_file = self.features_daily_label_dir / 'label.npy'
        if not label_file.exists():
            raise FileNotFoundError(f"标签文件不存在: {label_file}，请先执行步骤3")
        label_shape = list(np.load(str(label_file), allow_pickle=True).shape)
        
        temp_configs = []
        
        for atom_config in atom_configs:
            config_name = atom_config['name']
            template_path = atom_config['template']
            model_path = atom_config['model_path']
            output_dir = atom_config.get('output_dir', f"predictions/pred_{config_name}")
            csv_name = atom_config.get('csv_name', f"{config_name}.csv")
            feature_name = atom_config.get('feature_name', f"fea_{config_name}")
            feature_dir_name = atom_config.get('feature_dir', f"features/{config_name}")
            
            self.logger.info(f"处理ATOM配置: {config_name}")
            
            # 查找对应的feature文件
            feature_dir = self.date_dir / feature_dir_name
            feature_file = feature_dir / 'features.npy'
            
            if not feature_file.exists():
                raise FileNotFoundError(f"特征文件不存在: {feature_file}，请先执行步骤2")
            
            # 读取feature的shape
            feature_shape = list(np.load(str(feature_file), allow_pickle=True).shape)
            self.logger.info(f"读取到的数据shape:")
            self.logger.info(f"  label: {label_shape}")
            self.logger.info(f"  feature ({config_name}): {feature_shape}")
            
            # 读取原始配置
            with open(template_path, 'r', encoding='utf-8') as f:
                original_config = yaml.load(f, Loader=yaml.FullLoader)
            
            # 创建输出目录
            prediction_output_dir = self.date_dir / output_dir
            prediction_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 创建临时配置文件
            temp_config = self.config_dir / f'atom_{config_name}.yaml'
            
            # 更新配置（checkpoint_dir 随 atom_dir 自动适配）
            model_path_str = str(model_path)
            updates = {
                'data.predict.start_date': predict_start_date,
                'data.predict.end_date': predict_end_date,
                'data.predict.export_result_dir': str(prediction_output_dir),
                'data.predict.valid': str(self.features_daily_label_dir / 'valid.npy'),
                'data.predict.model_path': model_path_str,
                'data.train.model_path': model_path_str,
                'data.eval.model_path': model_path_str,
                'data.train.start_date': predict_start_date,
                'data.train.end_date': predict_end_date,
                'data.train.valid': str(self.features_daily_label_dir / 'valid.npy'),
                'data.eval.start_date': predict_start_date,
                'data.eval.end_date': predict_end_date,
                'data.eval.valid': str(self.features_daily_label_dir / 'valid.npy'),
                'main.checkpoint_dir': str(self.atom_checkpoint_dir),
                'main.logs_path': str(self.log_dir / 'atom'),
            }
            
            # 更新subdataset_list中的路径和shape
            predict_config = original_config.get('data', {}).get('predict', {})
            predict_subdataset_list = predict_config.get('subdataset_list', [])
            
            # 查找 label 和 feature 在 subdataset_list 中的索引位置
            label_idx = None
            feature_idx = None
            for i, subdataset in enumerate(predict_subdataset_list):
                if isinstance(subdataset, dict):
                    for name in subdataset.keys():
                        if name == 'label':
                            label_idx = i
                        elif name == feature_name:
                            feature_idx = i
            
            # 更新 predict, train, eval 的 subdataset_list
            for section in ['predict', 'train', 'eval']:
                if label_idx is not None:
                    updates[f'data.{section}.subdataset_list.{label_idx}.label.data_path'] = str(self.features_daily_label_dir)
                    updates[f'data.{section}.subdataset_list.{label_idx}.label.shape'] = label_shape
                
                if feature_idx is not None:
                    updates[f'data.{section}.subdataset_list.{feature_idx}.{feature_name}.data_path'] = str(feature_dir)
                    updates[f'data.{section}.subdataset_list.{feature_idx}.{feature_name}.shape'] = feature_shape
            
            self.logger.info(f"更新 {config_name} 配置:")
            self.logger.info(f"  model_path: {model_path_str}")
            self.logger.info(f"  label shape: {label_shape}")
            self.logger.info(f"  {feature_name} shape: {feature_shape}")
            
            update_yaml_config(
                template_path,
                updates,
                temp_config
            )
            
            # 执行命令（--upath 必需，--experiment-id 控制输出 csv 文件名）
            upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
            cmd = [
                'python', 'main_atom.py',
                'predict',
                '-c', str(temp_config),
                '--upath', upath,
                '--runner', 'Simple',
                '--experiment-id', config_name,
            ]
            
            run_command(cmd, self.logger)
            self.logger.info(f"ATOM配置 {config_name} 完成")
            temp_configs.append(temp_config)
        
        self.logger.info("步骤4完成: ATOM模型预测（所有配置）")
        return temp_configs

    def step6_holds(self):
        """步骤6: Hold 生成（holds/run.py，不依赖 qlib）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤6: Hold 生成")
        self.logger.info("=" * 70)

        if 'holds' not in self.config_templates:
            raise ValueError("未找到 holds 配置，请在 config_templates 中配置 holds")

        template_path = self.config_templates['holds']
        if not Path(template_path).exists():
            raise FileNotFoundError(f"holds 配置模板不存在: {template_path}")

        opts = getattr(self, 'holds_options', {}) or {}
        updates = {
            'base_dir': str(self.base_dir),
            'date': self.date_str,
            'hold_output_dir': str(self.holds_dir),
            'hold_output': 'hold_top.csv',
            'usim_path': str(self.usim_dir),
        }
        pred_signals = opts.get('pred_signals') or opts.get('signals')
        resolved_signals = []
        if pred_signals:
            for s in pred_signals:
                fp = s.get('file') or s.get('path') if isinstance(s, dict) else s
                w = s.get('weight', 1.0) if isinstance(s, dict) else 1.0
                if not Path(fp).is_absolute():
                    fp = str(self.date_dir / fp)
                resolved_signals.append({'file': fp, 'weight': w})
            updates['pred_signals'] = resolved_signals
        for k in [
            'strategy', 'topk', 'n_drop', 'weight_method', 'weight_method_kwargs',
            'hold_sync_dir', 'stop_loss', 'max_stocks_per_industry', 'industry_type',
            'max_stocks_per_class', 'class_type', 'class_indices', 'index_pool', 'vol_scaling',
        ]:
            if k in opts:
                updates[k] = opts[k]
        if self.start_date:
            updates['start_date'] = self.start_date
        if self.end_date:
            updates['end_date'] = self.end_date

        temp_config = self.config_dir / 'holds.yaml'
        update_yaml_config(template_path, updates, temp_config)

        self.logger.info("步骤6: Hold 生成（holds/run.py）")
        log_file = self.log_dir / 'holds.log'
        run_command([
            'python', 'holds/run.py',
            '--config', str(temp_config),
        ], self.logger)

        hold_file = self.holds_dir / 'hold_top.csv'
        if hold_file.exists():
            self.logger.info(f"Hold 已生成: {hold_file}（供 backtest、trader 使用）")

        self.logger.info("步骤6完成: Hold 生成")
        return temp_config

    def step7_backtest(self):
        """步骤7: 回测（backtest/run.py，qlib HoldBasedStrategy）"""
        self.logger.info("=" * 70)
        self.logger.info("步骤7: 回测 PnL")
        self.logger.info("=" * 70)

        hold_file = self.holds_dir / 'hold_top.csv'
        if not hold_file.exists():
            raise FileNotFoundError(f"持仓文件不存在: {hold_file}，请先执行步骤 holds")

        if 'backtest' not in self.config_templates:
            raise ValueError("未找到 backtest 配置，请在 config_templates 中配置 backtest")

        template_path = self.config_templates['backtest']
        if not Path(template_path).exists():
            raise FileNotFoundError(f"backtest 配置模板不存在: {template_path}")

        opts = getattr(self, 'backtest_options', {}) or {}
        out_dir = getattr(self, 'backtest_output_dir', self.holds_dir)
        updates = {
            'base_dir': str(self.base_dir),
            'date': self.date_str,
            'usim_path': str(self.usim_dir),
            'qlib_dir': str(out_dir / 'qlib'),
            'output_dir': str(out_dir),
            'hold_path': str(hold_file),
        }
        if self.start_date:
            updates['start_date'] = self.start_date
        if self.end_date:
            updates['end_date'] = self.end_date
        for k in ['init_cash', 'trade_fee', 'sell_tax', 'benchmark', 'deal_price', 'limit_threshold', 'split_date']:
            if k in opts:
                updates[k] = opts[k]

        temp_config = self.config_dir / 'backtest.yaml'
        update_yaml_config(template_path, updates, temp_config)

        self.logger.info("步骤7: 回测（backtest/backtest.py）")
        log_file = self.log_dir / 'backtest.log'
        run_command([
            'python', 'backtest/backtest.py',
            '--config', str(temp_config),
            '--log', str(log_file),
        ], self.logger)

        self.logger.info("步骤7完成: 回测 PnL")
        return temp_config

    def step7_trader(self):
        """步骤7: 执行trader持仓分析"""
        self.logger.info("=" * 70)
        self.logger.info("步骤7: Trader持仓分析")
        self.logger.info("=" * 70)
        
        # 检查配置是否存在
        if 'trader' not in self.config_templates:
            raise ValueError("未找到trader配置，请在config_templates中配置trader")
        
        # 创建临时配置文件（保存到按日期命名的目录）
        temp_config = self.config_dir / 'trader.yaml'
        
        # 检查持仓文件是否存在（holds 模块输出）
        hold_file = self.holds_dir / 'hold_top.csv'
        if not hold_file.exists():
            raise FileNotFoundError(f"持仓文件不存在: {hold_file}，请先执行步骤 holds")
        
        # 更新配置：自动适配hold_path和upath - 跨平台路径
        template_path = self.config_templates['trader']
        if template_path.exists():
            upath = str(Path(self.usim_dir).as_posix()).rstrip('/') + '/'
            updates = {
                'hold_path': str(hold_file),
                'upath': upath
            }
            
            # 如果配置中有start_date和end_date，也更新它们
            if self.start_date:
                updates['start_date'] = self.start_date
            if self.end_date:
                updates['end_date'] = self.end_date
            opts = getattr(self, 'backtest_options', {}) or {}
            for k in ('split_date', 'init_cash', 'trade_fee', 'sell_tax'):
                if k in opts:
                    updates[k] = opts[k]
            
            update_yaml_config(
                template_path,
                updates,
                temp_config
            )
            self.logger.info(f"已更新trader配置:")
            self.logger.info(f"  hold_path: {hold_file}")
            self.logger.info(f"  upath: {upath}")
        else:
            raise FileNotFoundError(f"Trader配置文件模板不存在: {template_path}")
        
        # 执行命令
        log_file = self.log_dir / 'trader.log'
        cmd = [
            'python', 'trader/trader.py',
            '--config', str(temp_config),
            '--log', str(log_file)
        ]
        
        run_command(cmd, self.logger)
        self.logger.info("步骤7完成: Trader持仓分析")
        
        return temp_config
    
    def _get_progress_file(self):
        """获取进度文件路径"""
        return self.config_dir / 'progress.json'
    
    def _get_config_hash(self):
        """计算配置的哈希值，用于判断配置是否相同"""
        config_str = json.dumps({
            'start_date': self.start_date,
            'end_date': self.end_date,
            'usim_start_date': self.usim_start_date,
            'backdays': self.backdays,
            'base_dir': str(self.base_dir),
            'atom_model_path': str(self.atom_model_path)
        }, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()
    
    def _load_progress(self):
        """加载执行进度"""
        progress_file = self._get_progress_file()
        self.logger.info(f"尝试加载进度文件: {progress_file}")
        
        # 一次性迁移：检查旧位置是否存在 progress.json，如果存在则迁移到新位置
        old_progress_file = self.base_dir / 'yamls' / self.date_str / 'progress.json'
        if old_progress_file.exists() and not progress_file.exists():
            self.logger.info(f"发现旧位置的进度文件: {old_progress_file}，正在迁移到新位置...")
            try:
                # 确保新位置目录存在
                progress_file.parent.mkdir(parents=True, exist_ok=True)
                # 复制文件
                shutil.copy2(old_progress_file, progress_file)
                self.logger.info(f"进度文件已从旧位置迁移到新位置: {progress_file}")
                # 删除旧文件
                old_progress_file.unlink()
                self.logger.info(f"已删除旧位置的进度文件: {old_progress_file}")
            except Exception as e:
                self.logger.warning(f"迁移旧进度文件失败: {e}，将从头开始执行", exc_info=True)
        
        # 检查新位置
        if progress_file.exists():
            try:
                with open(progress_file, 'r', encoding='utf-8') as f:
                    progress = json.load(f)
                self.logger.info(f"成功加载进度文件，已完成步骤: {progress.get('completed_steps', [])}")
                
                # 检查配置是否相同
                saved_hash = progress.get('config_hash')
                current_hash = self._get_config_hash()
                if saved_hash == current_hash:
                    self.logger.info(f"配置哈希匹配（{saved_hash[:8] if saved_hash else 'None'}...），将从中断处继续执行")
                    return progress
                else:
                    self.logger.info(f"配置已更改（保存的哈希: {saved_hash[:8] if saved_hash else 'None'}...，当前哈希: {current_hash[:8]}...），重新开始执行")
            except Exception as e:
                self.logger.warning(f"加载进度文件失败: {e}，重新开始执行", exc_info=True)
        else:
            self.logger.info(f"进度文件不存在: {progress_file}，将从头开始执行")
        
        return {'completed_steps': [], 'config_hash': None}
    
    def _save_progress(self, completed_steps):
        """保存执行进度"""
        progress_file = self._get_progress_file()
        # 确保目录存在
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
            self.logger.info(f"已完成步骤: {completed_steps}")
        except Exception as e:
            self.logger.warning(f"保存进度文件失败: {e}", exc_info=True)
    
    def _check_step_completed(self, step):
        """检查步骤是否已完成"""
        # 检查步骤的输出文件是否存在
        step_checks = {
            'downloader': lambda: (Path(self.raw_data_dir) / 'tradedays.txt').exists(),
            'usim': lambda: (self.usim_dir / 'BaseData' / 'close.npy').exists(),
            'rama': lambda: (self.features_daily_m_dir / 'features.npy').exists() and (self.features_daily_label_dir / 'label.npy').exists(),
            'atom': lambda: list(self.predictions_dir.glob('**/*.csv')) != [],
            'holds': lambda: (self.holds_dir / 'hold_top.csv').exists(),
            'backtest': lambda: (getattr(self, 'backtest_output_dir', self.holds_dir) / 'backtest_summary.json').exists(),
            'trader': lambda: (self.log_dir / 'trader.log').exists(),
            'rama_daily_m': lambda: (self.features_daily_m_dir / 'features.npy').exists(),
            'rama_daily_label': lambda: (self.features_daily_label_dir / 'label.npy').exists(),
            'atom_predict': lambda: list(self.predictions_dir.glob('**/*.csv')) != []
        }
        
        if step in step_checks:
            return step_checks[step]()
        return False
    
    def run(self, steps=None, resume=True):
        """
        执行完整流程
        
        Args:
            steps: 要执行的步骤列表，如果为None则执行所有步骤
                   可选值: ['downloader', 'usim', 'rama', 'atom', 'holds', 'backtest', 'trader']
            resume: 是否启用断点续传（默认True）
        """
        if steps is None:
            steps = ['downloader', 'usim', 'rama', 'atom', 'holds', 'backtest', 'trader']
        
        step_functions = {
            'downloader': self.step1_downloader,
            'usim': self.step1_usim,
            'rama': self._run_rama_steps,  # rama包含特征提取和标签提取
            'atom': self.step4_atom_predict,
            'holds': self.step6_holds,
            'backtest': self.step7_backtest,
            'trader': self.step7_trader,
            'rama_daily_m': self.step2_rama_daily_m,
            'rama_daily_label': self.step3_rama_daily_label,
            'atom_predict': self.step4_atom_predict
        }
        
        # 加载进度
        if resume:
            progress = self._load_progress()
            completed_steps = set(progress.get('completed_steps', []))
            self.logger.info(f"已完成的步骤: {completed_steps}")
        else:
            completed_steps = set()
        
        temp_configs = []
        executed_steps = []
        
        try:
            for step in steps:
                if step not in step_functions:
                    self.logger.warning(f"未知步骤: {step}，跳过")
                    continue
                
                # 检查步骤是否已完成
                if resume and step in completed_steps:
                    self.logger.info(f"步骤 {step} 在进度文件中标记为已完成，检查输出文件...")
                    # 验证输出文件是否存在
                    if self._check_step_completed(step):
                        self.logger.info(f"步骤 {step} 已完成（输出文件存在），跳过")
                        executed_steps.append(step)
                        continue
                    else:
                        self.logger.warning(f"步骤 {step} 标记为已完成，但输出文件不存在，将重新执行")
                        # 从已完成步骤中移除，以便重新执行
                        completed_steps.discard(step)
                
                self.logger.info(f"开始执行步骤: {step}")
                func = step_functions[step]
                temp_config = func()
                # 处理返回列表的情况（step2和step4可能返回多个配置）
                if isinstance(temp_config, list):
                    temp_configs.extend(temp_config)
                else:
                    temp_configs.append(temp_config)
                executed_steps.append(step)
                
                # 保存进度
                if resume:
                    self._save_progress(executed_steps)
                    self.logger.info(f"步骤 {step} 执行完成，进度已保存")
            
            self.logger.info("=" * 70)
            self.logger.info("所有步骤执行完成！")
            self.logger.info("=" * 70)
            self.logger.info(f"最终输出文件:")
            self.logger.info(f"  持仓文件: {self.holds_dir / 'hold_top.csv'}")
            self.logger.info(f"  预测文件: {self.predictions_dir / 'pred_daily_m' / 'daily_m.csv'}")
            self.logger.info(f"  配置文件目录: {self.config_dir}")
            self.logger.info(f"  配置文件列表:")
            for temp_config in temp_configs:
                if temp_config.exists():
                    self.logger.info(f"    - {temp_config.name}")
            self.logger.info("=" * 70)
            
            # 清除进度文件（所有步骤完成）
            if resume:
                progress_file = self._get_progress_file()
                if progress_file.exists():
                    progress_file.unlink()
                    self.logger.info("所有步骤完成，已清除进度文件")
            
        except Exception as e:
            self.logger.error(f"流程执行失败: {e}", exc_info=True)
            # 保存当前进度
            if resume:
                self._save_progress(executed_steps)
                self.logger.info(f"已保存执行进度，下次可以从步骤 {executed_steps[-1] if executed_steps else '开始'} 继续执行")
            raise
        finally:
            # 可选：清理临时配置文件
            # for temp_config in temp_configs:
            #     if temp_config.exists():
            #         temp_config.unlink()
            pass


def load_config(config_path=None):
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径，如果为None则使用默认路径
    
    Returns:
        配置字典
    """
    if config_path is None:
        config_path = project_root / 'yamls' / 'script' / 'daily_pipeline.yaml'
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = project_root / config_path
    
    config = {}
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.load(f, Loader=yaml.FullLoader) or {}
    else:
        print(f"警告: 配置文件不存在: {config_path}，使用默认配置")
        print(f"  若使用华泰 pipeline，请指定: --config resource/huatai/yamls/pipeline.yaml")
    
    return config


def main():
    parser = argparse.ArgumentParser(
        description='每日数据流程自动化脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认配置文件
  python pipeline/pipeline.py
  
  # 指定配置文件
  python pipeline/pipeline.py --config yamls/pipeline/pipeline_linux.yaml  # or pipeline_windows.yaml
  
  # 命令行参数覆盖配置文件
  python pipeline/pipeline.py --end-date 20250128 --base-dir ./custom_dir
  
  # 只执行特定步骤
  python pipeline/pipeline.py --steps trader
        """
    )
    parser.add_argument('--config', type=str, default=None,
                        help='配置文件路径（YAML格式），默认为 yamls/script/daily_pipeline.yaml')
    parser.add_argument('--end-date', type=str, default=None,
                        help='结束日期 (YYYYMMDD格式)，覆盖配置文件中的设置')
    parser.add_argument('--start-date', type=str, default=None,
                        help='开始日期 (YYYYMMDD格式)，覆盖配置文件中的设置')
    parser.add_argument('--backdays', type=int, default=None,
                        help='USIM流程需要的历史数据天数，覆盖配置文件中的设置')
    parser.add_argument('--base-dir', type=str, default=None,
                        help='基础输出目录，覆盖配置文件中的设置')
    parser.add_argument('--atom-model-path', type=str, default=None,
                        help='ATOM预测时使用的模型路径，覆盖配置文件中的设置')
    parser.add_argument('--steps', type=str, nargs='+', default=None,
                        help='要执行的步骤，覆盖配置文件中的设置。可选: usim, rama, atom, holds, backtest, trader')
    parser.add_argument('--no-resume', action='store_true',
                        help='禁用断点续传，强制重新执行所有步骤')
    parser.add_argument('--log', type=str, default=None,
                        help='日志文件路径（可选）')
    parser.add_argument('--run-env', type=str, choices=['linux', 'windows'], default=None,
                        help='运行环境，覆盖配置文件中的 run_env')
    
    args = parser.parse_args()
    
    # 加载配置文件
    config = load_config(args.config)
    
    # 合并配置（命令行参数优先）
    # 处理 end_date
    if args.end_date:
        end_date = args.end_date
    else:
        end_date = config.get('end_date')
    
    # 转换 end_date（处理 None 和 'null' 字符串）
    if end_date is None or (isinstance(end_date, str) and end_date.lower() == 'null'):
        end_date = None
    elif isinstance(end_date, str):
        end_date = int(end_date)
    elif isinstance(end_date, int):
        pass
    else:
        end_date = None
    
    # 处理 start_date
    if args.start_date:
        start_date = args.start_date
    else:
        start_date = config.get('start_date')
    
    # 转换 start_date（处理 None 和 'null' 字符串）
    if start_date is None or (isinstance(start_date, str) and start_date.lower() == 'null'):
        start_date = None
    elif isinstance(start_date, str):
        start_date = int(start_date)
    elif isinstance(start_date, int):
        pass
    else:
        start_date = None
    
    backdays = args.backdays if args.backdays is not None else config.get('backdays', 365)
    base_dir = args.base_dir or config.get('base_dir')
    atom_model_path = args.atom_model_path or config.get('atom_model_path')
    resource_dir = config.get('resource_dir')
    run_env = args.run_env or config.get('run_env', 'linux')  # linux | windows

    # 仅在自动模式（end_date 未指定）下检查：非交易日不执行
    if end_date is None:
        today_int = date_to_int(datetime.now())
        if not is_trading_day_tushare(today_int):
            msg = f"今日 {today_int} 非A股交易日，跳过执行"
            if args.log:
                Path(args.log).parent.mkdir(parents=True, exist_ok=True)
                with open(args.log, 'a', encoding='utf-8') as f:
                    f.write(msg + '\n')
            print(msg)
            sys.exit(0)

    # 处理配置模板：支持新结构（模块化）和旧结构（扁平化）
    config_templates = None
    
    # 检查是否是新结构（模块化）
    if 'downloader' in config or 'usim' in config or 'rama' in config or 'atom' in config or 'holds' in config or 'backtest' in config or 'trader' in config:
        # 新结构：模块化配置
        config_templates = {}
        
        # downloader配置
        if 'downloader' in config:
            config_templates['downloader'] = config['downloader']
        
        # usim配置
        if 'usim' in config:
            config_templates['usim'] = config['usim']
        
        # rama配置
        if 'rama' in config:
            rama_config = config['rama']
            if isinstance(rama_config, dict):
                # 支持新字段名和旧字段名（向后兼容）
                rama_section = {}
                if 'label' in rama_config or 'daily_label' in rama_config:
                    rama_section['label'] = rama_config.get('label') or rama_config.get('daily_label')
                if 'features' in rama_config or 'configs' in rama_config:
                    rama_section['features'] = rama_config.get('features') or rama_config.get('configs')
                if rama_section:
                    config_templates['rama'] = rama_section
        
        # atom配置
        if 'atom' in config:
            atom_config = config['atom']
            if isinstance(atom_config, dict):
                # 支持新字段名 models 和旧字段名 configs（向后兼容）
                if 'models' in atom_config or 'configs' in atom_config:
                    config_templates['atom'] = {
                        'models': atom_config.get('models') or atom_config.get('configs')
                    }
        
        if 'holds' in config:
            config_templates['holds'] = config['holds']
        if 'backtest' in config:
            config_templates['backtest'] = config['backtest']

        # trader配置
        if 'trader' in config:
            config_templates['trader'] = config['trader']
        
    else:
        # 旧结构：扁平化配置（向后兼容）
        config_templates = config.get('config_templates')
    
    steps = args.steps if args.steps is not None else config.get('steps', [])

    def _module_dir(mod, key):
        return config.get(mod, {}).get('dir') or config.get(key)

    raw_data_dir = _module_dir('downloader', 'raw_data_dir')
    usim_dir = _module_dir('usim', 'usim_dir')
    rama_dir = _module_dir('rama', 'rama_dir')
    atom_dir = _module_dir('atom', 'atom_dir')
    holds_dir = _module_dir('holds', 'holds_dir')
    backtest_dir = _module_dir('backtest', 'backtest_dir')
    predictions_dir = _module_dir('atom', 'predictions_dir')  # atom 产出
    service_dir = _module_dir('service', 'service_dir')
    trader_dir = _module_dir('trader', 'trader_dir')

    # 如果steps是空列表，则执行所有步骤
    if steps == []:
        steps = None
    
    # 运行环境校验（可选）
    import platform
    current_platform = 'windows' if platform.system() == 'Windows' else 'linux'
    if run_env != current_platform:
        import warnings
        warnings.warn(f"配置中 run_env={run_env}，当前系统为 {platform.system()}。"
                      f"若在 Windows 运行华泰 service/huatai_trader，请使用 pipeline_windows.yaml")
    
    # 创建流程管理器
    pipeline = DailyPipeline(
        end_date=end_date,
        start_date=start_date,
        backdays=backdays,
        base_dir=base_dir,
        raw_data_dir=raw_data_dir,
        usim_dir=usim_dir,
        rama_dir=rama_dir,
        atom_dir=atom_dir,
        holds_dir=holds_dir,
        backtest_dir=backtest_dir,
        predictions_dir=predictions_dir,
        service_dir=service_dir,
        trader_dir=trader_dir,
        atom_model_path=atom_model_path,
        config_templates=config_templates,
        resource_dir=resource_dir
    )
    
    # 执行流程
    resume = not args.no_resume
    pipeline.run(steps=steps, resume=resume)


if __name__ == '__main__':
    main()
