#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诊断 main_model.py 和 main_atom.py IC 差异的原因

虽然预测值相同（PearsonCorrelationAll = 1.0），但 IC 不同（0.25 vs 0.09）
说明计算 IC 时使用的 target/label 或 mask 可能不同
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atom.metrics.core import PearsonCorrelationAll

def diagnose_ic_difference():
    """
    诊断 IC 差异的原因
    """
    print("=" * 80)
    print("诊断 main_model.py 和 main_atom.py IC 差异")
    print("=" * 80)
    print("\n假设：预测值相同，但 IC 不同，说明 target 或 mask 不同")
    print("\n需要检查：")
    print("1. 两个文件使用的 target/label 是否相同")
    print("2. 两个文件使用的 mask 是否相同")
    print("3. 数据对齐方式是否相同")
    print("4. IC 计算时的数据形状是否相同")
    
    # 读取预测文件
    pred_file1 = 'output/predictions/pred_daily_h_new/daily_h_new.csv'
    pred_file2 = 'output/predictions/daily_h_new.csv'
    
    print(f"\n预测文件1: {pred_file1}")
    print(f"预测文件2: {pred_file2}")
    
    # 检查预测文件是否存在
    if not os.path.exists(pred_file1):
        print(f"  ⚠️  文件不存在: {pred_file1}")
        return
    if not os.path.exists(pred_file2):
        print(f"  ⚠️  文件不存在: {pred_file2}")
        return
    
    print("\n" + "=" * 80)
    print("建议的检查步骤：")
    print("=" * 80)
    print("\n1. 检查 main_model.py 中使用的 target/label 路径：")
    print("   - 查看 load_data_from_atom_config 函数")
    print("   - 检查 label_defs 配置")
    print("   - 检查 label_idx 和 label_dim")
    
    print("\n2. 检查 main_atom.py 中使用的 target/label：")
    print("   - 查看 atom 框架如何加载 label")
    print("   - 检查配置中的 label_defs")
    print("   - 检查数据加载逻辑")
    
    print("\n3. 检查 mask 的处理：")
    print("   - main_model.py: mask_eval_2d_fixed = (~np.isnan(pred_eval_2d) & ~np.isnan(y_eval_2d) & (mask_eval_2d > 0)).astype(float)")
    print("   - main_atom.py: 检查 StockTracer 如何处理 mask")
    
    print("\n4. 检查数据 reshape 方式：")
    print("   - main_model.py: 使用 idx_map 进行 reshape")
    print("   - main_atom.py: 使用 StockTracer.get_result 进行 reshape")
    
    print("\n5. 检查 IC 计算时的数据形状：")
    print("   - main_model.py: [Days, Stocks]")
    print("   - main_atom.py: 检查 StockTracer.summary 中的数据形状")
    
    print("\n" + "=" * 80)
    print("可能的原因：")
    print("=" * 80)
    print("\n1. Target/Label 不同：")
    print("   - main_model.py 和 main_atom.py 可能使用了不同的 label_idx")
    print("   - 或者 label 的提取方式不同")
    
    print("\n2. Mask 不同：")
    print("   - mask 的处理逻辑可能不同")
    print("   - 或者 mask 的来源不同")
    
    print("\n3. 数据对齐方式不同：")
    print("   - 日期对齐方式可能不同")
    print("   - 股票对齐方式可能不同")
    
    print("\n4. IC 计算时的数据形状不同：")
    print("   - 虽然最终都是 [Days, Stocks]，但中间处理可能不同")
    print("   - 可能导致某些样本被包含或排除")
    
    print("\n" + "=" * 80)
    print("建议的调试方法：")
    print("=" * 80)
    print("\n1. 在 main_model.py 中添加调试输出：")
    print("   - 打印 y_eval_2d_fixed 的统计信息")
    print("   - 打印 mask_eval_2d_fixed 的统计信息")
    print("   - 打印计算 IC 前的数据形状")
    
    print("\n2. 在 main_atom.py 中添加调试输出：")
    print("   - 打印 StockTracer.get_result 返回的数据统计信息")
    print("   - 打印计算 IC 前的数据形状")
    
    print("\n3. 比较两个文件中的：")
    print("   - target/label 的统计信息（mean, std, min, max）")
    print("   - mask 的有效样本数量")
    print("   - 数据形状")
    
    print("\n4. 使用相同的 target 和 mask 重新计算 IC：")
    print("   - 如果 IC 相同，说明问题在 target/mask")
    print("   - 如果 IC 不同，说明问题在 IC 计算逻辑")


if __name__ == '__main__':
    diagnose_ic_difference()
