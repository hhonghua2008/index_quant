#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
计算两个CSV文件之间的PearsonCorrelationAll指标
"""

import os
import sys
import pandas as pd
import numpy as np
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atom.metrics.core import PearsonCorrelationAll


def load_csv_to_tensor(csv_path):
    """
    加载CSV文件并转换为torch.Tensor
    
    Args:
        csv_path: CSV文件路径
        
    Returns:
        data: torch.Tensor, 数据值
        index: pandas.Index, 行索引
        columns: pandas.Index, 列索引
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"文件不存在: {csv_path}")
    
    # 读取CSV文件，第一列作为索引
    df = pd.read_csv(csv_path, index_col=0)
    
    # 转换为numpy数组，然后转为torch.Tensor
    data = torch.from_numpy(df.values.astype(np.float32))
    
    return data, df.index, df.columns


def calculate_pearson_correlation_all(file1_path, file2_path):
    """
    计算两个CSV文件之间的PearsonCorrelationAll指标
    
    Args:
        file1_path: 第一个CSV文件路径
        file2_path: 第二个CSV文件路径
        
    Returns:
        correlation: float, PearsonCorrelationAll指标值
    """
    print(f"正在加载文件1: {file1_path}")
    data1, index1, columns1 = load_csv_to_tensor(file1_path)
    print(f"  形状: {data1.shape}, 索引数量: {len(index1)}, 列数量: {len(columns1)}")
    
    print(f"正在加载文件2: {file2_path}")
    data2, index2, columns2 = load_csv_to_tensor(file2_path)
    print(f"  形状: {data2.shape}, 索引数量: {len(index2)}, 列数量: {len(columns2)}")
    
    # 对齐索引和列
    common_index = index1.intersection(index2)
    common_columns = columns1.intersection(columns2)
    
    if len(common_index) == 0:
        raise ValueError("两个文件没有共同的行索引")
    if len(common_columns) == 0:
        raise ValueError("两个文件没有共同的列")
    
    print(f"\n对齐数据:")
    print(f"  共同行数: {len(common_index)}")
    print(f"  共同列数: {len(common_columns)}")
    
    # 重新索引并提取共同部分
    df1 = pd.read_csv(file1_path, index_col=0)
    df2 = pd.read_csv(file2_path, index_col=0)
    
    df1_aligned = df1.reindex(index=common_index, columns=common_columns)
    df2_aligned = df2.reindex(index=common_index, columns=common_columns)
    
    # 处理NaN值：创建mask，NaN位置设为0（无效），有效值设为1
    mask1 = (~df1_aligned.isna()).astype(np.float32)
    mask2 = (~df2_aligned.isna()).astype(np.float32)
    
    # 两个文件都有效的位置
    valid_mask = (mask1 * mask2).values
    
    # 填充NaN为0（PearsonCorrelationAll会通过mask忽略这些值）
    df1_aligned = df1_aligned.fillna(0.0)
    df2_aligned = df2_aligned.fillna(0.0)
    
    # 转换为tensor
    data1_aligned = torch.from_numpy(df1_aligned.values.astype(np.float32))
    data2_aligned = torch.from_numpy(df2_aligned.values.astype(np.float32))
    sample_weight = torch.from_numpy(valid_mask.astype(np.float32))
    
    # 展平为一维数组
    data1_flat = data1_aligned.flatten()
    data2_flat = data2_aligned.flatten()
    sample_weight_flat = sample_weight.flatten()
    
    print(f"\n计算PearsonCorrelationAll指标...")
    print(f"  数据1形状: {data1_flat.shape}")
    print(f"  数据2形状: {data2_flat.shape}")
    print(f"  有效样本数: {sample_weight_flat.sum().item():.0f} / {len(sample_weight_flat)}")
    
    # 创建PearsonCorrelationAll指标实例
    metric = PearsonCorrelationAll(avg_len=1, weighted=False, biased=False)
    
    # 计算相关性（传入sample_weight来处理NaN值）
    correlation = metric(data1_flat, data2_flat, sample_weight=sample_weight_flat, to_string=False)
    
    # 如果返回的是tensor，转换为float
    if isinstance(correlation, torch.Tensor):
        correlation = correlation.item()
    
    return correlation


if __name__ == '__main__':
    # 文件路径
    file1_path = 'output/predictions/pred_daily_h_new/daily_h_new.csv'
    file2_path = 'output/predictions/daily_h_new.csv'
    
    # 如果提供了命令行参数，使用命令行参数
    if len(sys.argv) >= 3:
        file1_path = sys.argv[1]
        file2_path = sys.argv[2]
    
    print("=" * 60)
    print("计算两个CSV文件之间的PearsonCorrelationAll指标")
    print("=" * 60)
    print(f"文件1: {file1_path}")
    print(f"文件2: {file2_path}")
    print("=" * 60)
    
    try:
        correlation = calculate_pearson_correlation_all(file1_path, file2_path)
        
        print("\n" + "=" * 60)
        print(f"PearsonCorrelationAll指标: {correlation:.6f}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
