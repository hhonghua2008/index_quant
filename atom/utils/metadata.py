#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
统一元数据管理模块

提供统一的接口来读取和管理 rama dump 产生的数据文件的元数据信息。
元数据文件（metadata.json）会在 rama dump 时自动生成（通过 rama.utils.metadata），包含：
- 数据文件的日期范围
- 股票列表
- 数据路径等信息

这样可以避免在 gen_atom_config.py 和 transform 函数中重复计算这些信息。

注意：元数据的创建和保存功能在 rama.utils.metadata 中，此模块只负责读取。
"""

import os
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

# DailyUniv 只在没有 metadata.json 或 metadata.json 中没有完整 dates/tickers 时才需要
try:
    from pearson.meta.meta import DailyUniv
    DAILYUNIV_AVAILABLE = True
except ImportError:
    DAILYUNIV_AVAILABLE = False


class MetadataManager:
    """元数据管理器，提供统一的元数据读取和索引计算接口"""
    
    def __init__(self, metadata_path: Optional[str] = None, rama_config_path: Optional[str] = None):
        """
        初始化元数据管理器
        
        Args:
            metadata_path: metadata.json 文件的路径（优先使用）
            rama_config_path: rama 配置文件的路径（如果 metadata.json 不存在，从配置中推断）
        """
        self.metadata = None
        self.univ = None  # 只在向后兼容时使用
        self.dates = None  # 日期数组（优先从 metadata.json 读取）
        self.tickers = None  # 股票列表（优先从 metadata.json 读取）
        
        if metadata_path and os.path.exists(metadata_path):
            self.metadata = self._load_metadata(metadata_path)
        elif rama_config_path:
            # 尝试从 rama 配置推断元数据路径
            rama_config = self._load_yaml(rama_config_path)
            if 'path' in rama_config:
                data_path = rama_config['path']
                metadata_path = self._get_metadata_path(data_path)
                if os.path.exists(metadata_path):
                    self.metadata = self._load_metadata(metadata_path)
                else:
                    # 如果 metadata.json 不存在，从 rama 配置创建元数据
                    self.metadata = self._create_metadata_from_config(rama_config)
        else:
            raise ValueError("Either metadata_path or rama_config_path must be provided")
        
        # 初始化日期和股票列表（优先从 metadata.json，否则使用 DailyUniv）
        self._init_univ()
    
    def _load_metadata(self, metadata_path: str) -> Dict[str, Any]:
        """加载元数据文件"""
        with open(metadata_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _load_yaml(self, yaml_path: str) -> Dict[str, Any]:
        """加载 YAML 文件"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _get_metadata_path(self, data_path: str) -> str:
        """根据数据文件路径获取元数据文件路径"""
        data_dir = os.path.dirname(data_path)
        return os.path.join(data_dir, 'metadata.json')
    
    def _create_metadata_from_config(self, rama_config: Dict[str, Any]) -> Dict[str, Any]:
        """从 rama 配置创建元数据（向后兼容，当 metadata.json 不存在时）"""
        data_config = rama_config.get('data', {})
        return {
            'data_file_date_range': {
                'start_date': data_config.get('start_date'),
                'end_date': data_config.get('end_date'),
            },
            'upath': data_config.get('upath'),
            'backdays': data_config.get('backdays', 0),
        }
    
    def _init_univ(self):
        """初始化日期和股票列表（优先从 metadata.json，否则使用 DailyUniv）"""
        if not self.metadata:
            raise ValueError("Metadata not loaded")
        
        # 优先从 metadata.json 中读取完整的 dates 和 tickers
        if 'dates' in self.metadata and 'tickers' in self.metadata:
            # metadata.json 中有完整信息，直接使用
            self.dates = np.array(self.metadata['dates'], dtype=np.int64)
            self.tickers = self.metadata['tickers']
            self.univ = None  # 不需要 DailyUniv
            return
        
        # 如果没有完整信息，尝试使用 DailyUniv（向后兼容）
        if not DAILYUNIV_AVAILABLE:
            raise ValueError(
                "metadata.json does not contain 'dates' and 'tickers', "
                "and DailyUniv is not available. "
                "Please ensure rama dump saves complete dates and tickers."
            )
        
        date_range = self.metadata.get('data_file_date_range', {})
        start_date = date_range.get('start_date')
        end_date = date_range.get('end_date')
        upath = self.metadata.get('upath')
        
        if not upath:
            raise ValueError("upath not found in metadata")
        
        # 使用 backdays=0 来计算 idx，因为数据文件的实际范围是从 start_date 到 end_date
        self.univ = DailyUniv(
            upath=upath,
            start_date=start_date,
            end_date=end_date,
            backdays=0  # backdays 不影响数据文件的索引
        )
        self.dates = self.univ.dates
        self.tickers = self.univ.tickers
    
    def get_date_indices(self, start_date: int, end_date: int) -> Tuple[int, int]:
        """
        计算日期范围对应的索引
        
        Args:
            start_date: 开始日期（YYYYMMDD）
            end_date: 结束日期（YYYYMMDD，包含）
        
        Returns:
            (start_idx, end_idx) - end_idx 是 exclusive 的
        """
        if self.dates is None:
            raise ValueError("Dates not initialized")
        
        # 使用 numpy 的 searchsorted 来查找索引（更高效）
        start_idx = int(np.searchsorted(self.dates, start_date, side='left'))
        # end_idx 通常是 exclusive，所以需要找到最后一个 <= end_date 的索引 + 1
        end_idx = int(np.searchsorted(self.dates, end_date, side='right'))
        
        # 确保索引在有效范围内
        total_days = len(self.dates)
        if start_idx < 0:
            start_idx = 0
        if start_idx >= total_days:
            start_idx = total_days - 1
        if end_idx > total_days:
            end_idx = total_days
        
        return start_idx, end_idx
    
    def get_dates(self, start_idx: int, end_idx: int) -> np.ndarray:
        """
        根据索引获取日期数组
        
        Args:
            start_idx: 开始索引
            end_idx: 结束索引（exclusive）
        
        Returns:
            日期数组
        """
        if self.dates is None:
            raise ValueError("Dates not initialized")
        
        return self.dates[start_idx:end_idx]
    
    def get_tickers(self) -> list:
        """获取股票列表"""
        if self.tickers is None:
            raise ValueError("Tickers not initialized")
        
        return self.tickers
    
    def get_data_shape(self, data_path: str) -> list:
        """
        从 .npy 文件获取 shape
        
        Args:
            data_path: .npy 文件路径
        
        Returns:
            shape 列表
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"File not found: {data_path}")
        
        data = np.load(data_path, allow_pickle=True)
        # 确保返回的是 Python 原生整数列表
        return [int(x) for x in data.shape]
    
    def get_valid_path(self, data_dir: str) -> Optional[str]:
        """
        获取 valid.npy 的路径
        
        Args:
            data_dir: 数据目录
        
        Returns:
            valid.npy 的路径，如果不存在则返回 None
        """
        valid_path = os.path.join(data_dir, 'valid.npy')
        if os.path.exists(valid_path):
            return valid_path
        return None


def load_metadata_from_npy(npy_path: str) -> Optional[MetadataManager]:
    """
    从 .npy 文件路径推断并加载元数据
    
    Args:
        npy_path: .npy 文件路径
    
    Returns:
        MetadataManager 实例，如果找不到元数据则返回 None
    """
    data_dir = os.path.dirname(npy_path)
    metadata_path = os.path.join(data_dir, 'metadata.json')
    
    if os.path.exists(metadata_path):
        return MetadataManager(metadata_path=metadata_path)
    
    return None


def convert_date_to_indices(
    config: Dict[str, Any],
    data_path: Optional[str] = None,
    default_start_idx: int = 0,
    default_end_idx: Optional[int] = None
) -> Tuple[int, int]:
    """
    从配置中解析日期或索引，并转换为索引
    
    优先使用 start_date/end_date，如果没有则使用 start_idx/end_idx（向后兼容）
    
    Args:
        config: 数据配置字典，可能包含：
            - start_date, end_date: 日期范围（YYYYMMDD格式）
            - start_idx, end_idx: 索引范围（向后兼容）
            - data_file_date_range: 数据文件的日期范围信息（可选）
        data_path: 数据文件路径（用于查找 metadata.json）
        default_start_idx: 默认起始索引
        default_end_idx: 默认结束索引（None 表示使用数据长度）
    
    Returns:
        (start_idx, end_idx) - 索引范围，end_idx 是 exclusive 的
    """
    # 优先检查是否有日期配置
    start_date = config.get('start_date')
    end_date = config.get('end_date')
    
    if start_date is not None or end_date is not None:
        # 尝试加载元数据
        metadata_manager = None
        
        # 方式1: 从 data_file_date_range 配置创建 MetadataManager
        data_file_date_range = config.get('data_file_date_range', {})
        if data_file_date_range and data_file_date_range.get('upath'):
            try:
                metadata_dict = {
                    'data_file_date_range': data_file_date_range,
                    'upath': data_file_date_range.get('upath'),
                }
                # 创建临时 MetadataManager
                temp_manager = MetadataManager.__new__(MetadataManager)
                temp_manager.metadata = metadata_dict
                temp_manager._init_univ()
                metadata_manager = temp_manager
            except Exception as e:
                logger = get_logger()
                logger.warning(f"Failed to create MetadataManager from data_file_date_range: {e}")
        
        # 方式2: 从数据路径查找 metadata.json
        if metadata_manager is None and data_path:
            metadata_manager = load_metadata_from_npy(data_path)
        
        if metadata_manager:
            # 使用 MetadataManager 计算索引
            if start_date is None:
                # 如果没有指定 start_date，使用数据文件的开始日期
                start_date = metadata_manager.metadata.get('data_file_date_range', {}).get('start_date', 0)
            if end_date is None:
                # 如果没有指定 end_date，使用数据文件的结束日期
                end_date = metadata_manager.metadata.get('data_file_date_range', {}).get('end_date')
            
            if start_date and end_date:
                start_idx, end_idx = metadata_manager.get_date_indices(start_date, end_date)
                return start_idx, end_idx
            elif start_date:
                # 只有 start_date，end_idx 使用默认值
                start_idx, _ = metadata_manager.get_date_indices(start_date, start_date)
                return start_idx, default_end_idx if default_end_idx is not None else len(metadata_manager.univ.dates)
            elif end_date:
                # 只有 end_date，start_idx 使用默认值
                _, end_idx = metadata_manager.get_date_indices(end_date, end_date)
                return default_start_idx, end_idx
    
    # 向后兼容：使用索引配置
    start_idx = config.get('start_idx', default_start_idx)
    end_idx = config.get('end_idx', default_end_idx)
    
    return start_idx, end_idx


def get_logger():
    """获取 logger（避免循环导入）"""
    try:
        from atom.utils.atom_logger import get_logger as _get_logger
        return _get_logger()
    except ImportError:
        import logging
        return logging.getLogger(__name__)


