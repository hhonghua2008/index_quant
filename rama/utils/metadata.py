#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Rama 元数据保存模块

用于在 rama dump 时保存元数据文件（metadata.json）。
这个模块只包含创建和保存元数据的函数，不依赖 atom 目录。
"""

import os
import json
from typing import Dict, Any, Tuple, Optional

try:
    from pearson.meta.meta import DailyUniv
    DAILYUNIV_AVAILABLE = True
except ImportError:
    DAILYUNIV_AVAILABLE = False


def create_metadata_from_rama_dump(
    data_path: str,
    rama_config: Dict[str, Any],
    data_shape: Tuple[int, ...],
    valid_shape: Optional[Tuple[int, ...]] = None,
    expressions: Optional[list] = None
) -> Dict[str, Any]:
    """
    创建元数据字典（用于 rama dump 时保存）
    
    Args:
        data_path: 数据文件路径
        rama_config: rama 配置字典
        data_shape: 数据 shape
        valid_shape: valid 数据的 shape（可选）
        expressions: 表达式列表（可选）
    
    Returns:
        元数据字典
    """
    data_config = rama_config.get('data', {})
    
    metadata = {
        'data_file_date_range': {
            'start_date': data_config.get('start_date'),
            'end_date': data_config.get('end_date'),
        },
        'upath': data_config.get('upath'),
        'backdays': data_config.get('backdays', 0),
        'data_shape': list(data_shape),
        'data_path': data_path,
    }
    
    if valid_shape:
        metadata['valid_shape'] = list(valid_shape)
    
    if expressions:
        metadata['expressions'] = expressions
    
    # 如果可能，保存日期和股票列表（需要初始化 DailyUniv）
    if DAILYUNIV_AVAILABLE:
        try:
            univ = DailyUniv(
                upath=data_config.get('upath'),
                start_date=data_config.get('start_date'),
                end_date=data_config.get('end_date'),
                backdays=0
            )
            # 保存完整的日期和股票列表（atom 需要这些信息来计算索引，不需要 DailyUniv）
            metadata['date_count'] = len(univ.dates)
            metadata['stock_count'] = len(univ.tickers)
            metadata['dates'] = univ.dates.tolist() if len(univ.dates) > 0 else []
            metadata['tickers'] = univ.tickers.tolist() if len(univ.tickers) > 0 else []
        except Exception:
            # 如果无法初始化 DailyUniv，跳过这部分
            pass
    
    return metadata


def save_metadata(metadata: Dict[str, Any], metadata_path: str):
    """
    保存元数据到 JSON 文件
    
    Args:
        metadata: 元数据字典
        metadata_path: 保存路径
    """
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
