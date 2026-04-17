#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
根据任务特点智能选择设备

基于性能测试结果，提供设备选择建议
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def get_device_recommendation():
    """根据任务特点推荐设备"""
    print("=" * 60)
    print("设备选择建议")
    print("=" * 60)
    print()
    
    print("基于性能测试结果：")
    print()
    print("小张量 (100x100):")
    print("  - CPU 更快（4-10倍）")
    print("  - 推荐: CPU")
    print()
    print("中等张量 (1000x1000):")
    print("  - CPU 和 GPU 性能相当")
    print("  - 推荐: 任选（CPU 可能更稳定）")
    print()
    print("大张量 (5000x5000):")
    print("  - GPU 更快（约2倍）")
    print("  - 推荐: GPU")
    print()
    
    print("=" * 60)
    print("针对 rama 特征挖掘的建议")
    print("=" * 60)
    print()
    
    print("rama 特征挖掘通常涉及：")
    print("  - 多个小到中等大小的特征张量")
    print("  - 频繁的表达式计算")
    print("  - 时间序列操作（可能涉及排序、中位数等）")
    print()
    
    print("考虑到：")
    print("  1. 小到中等张量：CPU 更快或相当")
    print("  2. macOS 12.x：很多操作不支持 MPS，会回退到 CPU")
    print("  3. 频繁的 CPU-GPU 数据传输开销")
    print()
    
    print("建议：")
    print("  ⚠ 对于 rama 特征挖掘，建议使用 CPU")
    print()
    print("  原因：")
    print("    1. 大部分操作涉及小到中等张量，CPU 更快")
    print("    2. 避免频繁的 CPU-GPU 数据传输")
    print("    3. macOS 12.x 下很多操作不支持 MPS")
    print("    4. CPU 更稳定，没有回退开销")
    print()
    
    print("如果：")
    print("  - 你的数据非常大（> 5000x5000）")
    print("  - 主要进行矩阵乘法等 GPU 友好操作")
    print("  - 升级到了 macOS 13.0+")
    print()
    print("  那么可以尝试使用 GPU")
    print()
    
    print("=" * 60)
    print("配置建议")
    print("=" * 60)
    print()
    print("在配置文件中设置：")
    print()
    print("  device: cpu  # 推荐：使用 CPU")
    print()
    print("或者删除 device 字段，使用默认的 CPU")
    print("=" * 60)


if __name__ == '__main__':
    get_device_recommendation()
