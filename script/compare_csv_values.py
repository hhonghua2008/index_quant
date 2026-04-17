#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
比较两个CSV文件的数值是否完全相同
"""

import os
import sys
import pandas as pd
import numpy as np

def compare_csv_values(file1_path, file2_path, tolerance=1e-10):
    """
    比较两个CSV文件的数值是否完全相同
    
    Args:
        file1_path: 第一个CSV文件路径
        file2_path: 第二个CSV文件路径
        tolerance: 浮点数比较的容差（默认1e-10）
        
    Returns:
        dict: 比较结果统计信息
    """
    print(f"正在加载文件1: {file1_path}")
    df1 = pd.read_csv(file1_path, index_col=0)
    print(f"  形状: {df1.shape}, 索引数量: {len(df1.index)}, 列数量: {len(df1.columns)}")
    
    print(f"正在加载文件2: {file2_path}")
    df2 = pd.read_csv(file2_path, index_col=0)
    print(f"  形状: {df2.shape}, 索引数量: {len(df2.index)}, 列数量: {len(df2.columns)}")
    
    # 对齐索引和列
    common_index = df1.index.intersection(df2.index)
    common_columns = df1.columns.intersection(df2.columns)
    
    if len(common_index) == 0:
        raise ValueError("两个文件没有共同的行索引")
    if len(common_columns) == 0:
        raise ValueError("两个文件没有共同的列")
    
    print(f"\n对齐数据:")
    print(f"  共同行数: {len(common_index)}")
    print(f"  共同列数: {len(common_columns)}")
    
    # 重新索引并提取共同部分
    df1_aligned = df1.reindex(index=common_index, columns=common_columns)
    df2_aligned = df2.reindex(index=common_index, columns=common_columns)
    
    # 转换为numpy数组
    arr1 = df1_aligned.values
    arr2 = df2_aligned.values
    
    # 检查NaN值
    nan_mask1 = pd.isna(df1_aligned)
    nan_mask2 = pd.isna(df2_aligned)
    both_nan = nan_mask1 & nan_mask2
    either_nan = nan_mask1 | nan_mask2
    
    # 统计NaN情况
    total_elements = arr1.size
    nan_in_both = both_nan.sum().sum()
    nan_in_either = either_nan.sum().sum()
    valid_elements = total_elements - nan_in_either
    
    print(f"\nNaN值统计:")
    print(f"  总元素数: {total_elements}")
    print(f"  两个文件都是NaN: {nan_in_both}")
    print(f"  任一文件是NaN: {nan_in_either}")
    print(f"  有效元素数: {valid_elements}")
    
    # 只比较非NaN的值
    valid_mask = ~either_nan
    arr1_valid = arr1[valid_mask]
    arr2_valid = arr2[valid_mask]
    
    if len(arr1_valid) == 0:
        print("\n警告: 没有有效的数值可以比较（所有值都是NaN）")
        return {
            'identical': False,
            'total_elements': total_elements,
            'valid_elements': 0,
            'identical_elements': 0,
            'different_elements': 0,
            'max_diff': None,
            'mean_diff': None,
            'std_diff': None
        }
    
    # 计算差异
    diff = arr1_valid - arr2_valid
    abs_diff = np.abs(diff)
    
    # 检查是否完全相同（考虑容差）
    identical_mask = abs_diff <= tolerance
    identical_count = identical_mask.sum()
    different_count = len(arr1_valid) - identical_count
    
    # 统计差异
    max_diff = abs_diff.max() if len(abs_diff) > 0 else 0
    mean_diff = abs_diff.mean() if len(abs_diff) > 0 else 0
    std_diff = abs_diff.std() if len(abs_diff) > 0 else 0
    
    print(f"\n数值比较结果:")
    print(f"  有效元素数: {len(arr1_valid)}")
    print(f"  完全相同元素数: {identical_count} ({identical_count/len(arr1_valid)*100:.2f}%)")
    print(f"  不同元素数: {different_count} ({different_count/len(arr1_valid)*100:.2f}%)")
    print(f"  最大绝对差异: {max_diff:.10e}")
    print(f"  平均绝对差异: {mean_diff:.10e}")
    print(f"  标准差: {std_diff:.10e}")
    
    # 如果存在差异，显示一些示例
    if different_count > 0:
        print(f"\n差异示例（前10个）:")
        diff_indices = np.where(~identical_mask)[0][:10]
        for idx in diff_indices:
            val1 = arr1_valid[idx]
            val2 = arr2_valid[idx]
            diff_val = diff[idx]
            print(f"  值1: {val1:.10e}, 值2: {val2:.10e}, 差异: {diff_val:.10e}")
        
        # 找出差异最大的位置
        max_diff_idx = np.argmax(abs_diff)
        val1_max = arr1_valid[max_diff_idx]
        val2_max = arr2_valid[max_diff_idx]
        print(f"\n最大差异位置:")
        print(f"  值1: {val1_max:.10e}")
        print(f"  值2: {val2_max:.10e}")
        print(f"  绝对差异: {abs_diff[max_diff_idx]:.10e}")
    
    # 判断是否完全相同
    is_identical = (different_count == 0) and (nan_in_either == nan_in_both)
    
    return {
        'identical': is_identical,
        'total_elements': total_elements,
        'valid_elements': len(arr1_valid),
        'identical_elements': identical_count,
        'different_elements': different_count,
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'std_diff': std_diff,
        'nan_in_both': nan_in_both,
        'nan_in_either': nan_in_either
    }


if __name__ == '__main__':
    # 文件路径
    file1_path = 'output/predictions/pred_daily_h_new/daily_h_new.csv'
    file2_path = 'output/predictions/daily_h_new.csv'
    
    # 如果提供了命令行参数，使用命令行参数
    if len(sys.argv) >= 3:
        file1_path = sys.argv[1]
        file2_path = sys.argv[2]
    
    tolerance = 1e-10
    if len(sys.argv) >= 4:
        tolerance = float(sys.argv[3])
    
    print("=" * 60)
    print("比较两个CSV文件的数值")
    print("=" * 60)
    print(f"文件1: {file1_path}")
    print(f"文件2: {file2_path}")
    print(f"容差: {tolerance}")
    print("=" * 60)
    
    try:
        result = compare_csv_values(file1_path, file2_path, tolerance=tolerance)
        
        print("\n" + "=" * 60)
        if result['identical']:
            print("结论: 两个文件的数值完全相同！")
        else:
            print("结论: 两个文件的数值不完全相同")
            print(f"  不同元素占比: {result['different_elements']/result['valid_elements']*100:.6f}%")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
