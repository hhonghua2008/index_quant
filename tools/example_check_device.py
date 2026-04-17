#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
简单的设备检查示例

演示如何在代码中查看是否使用了 Mac GPU
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    print("=" * 60)
    print("设备使用情况检查示例")
    print("=" * 60)
    print()
    
    # 1. 检查 PyTorch 和 MPS
    try:
        import torch
        print("✓ PyTorch 已安装")
        print(f"  版本: {torch.__version__}")
        print()
        
        # 检查 MPS
        if hasattr(torch.backends, 'mps'):
            mps_available = torch.backends.mps.is_available()
            mps_built = torch.backends.mps.is_built()
            print(f"MPS (Mac GPU) 状态:")
            print(f"  - Built: {mps_built}")
            print(f"  - Available: {mps_available}")
            if mps_available:
                print("  ✓ Mac GPU 可用！")
            else:
                print("  ⚠ Mac GPU 不可用（可能不是 Apple Silicon 或 macOS 版本过低）")
        else:
            print("⚠ PyTorch 版本不支持 MPS")
        print()
        
    except ImportError:
        print("❌ PyTorch 未安装")
        return
    
    # 2. 使用 rama 的设备检测函数
    print("使用 rama 的设备检测:")
    from rama.utils.common import get_device, check_tensor_device
    
    # 自动检测设备
    device = get_device('auto', verbose=True)
    print()
    
    # 3. 创建测试张量并检查设备
    print("创建测试张量:")
    try:
        test_tensor = torch.zeros(100, device=device)
        check_tensor_device(test_tensor, "测试张量")
        print(f"  张量形状: {test_tensor.shape}")
        print(f"  张量设备: {test_tensor.device}")
        print()
        
        # 执行一些计算来验证设备
        print("执行计算测试:")
        result = torch.sum(test_tensor ** 2)
        print(f"  计算结果: {result.item()}")
        check_tensor_device(result, "计算结果")
        
    except Exception as e:
        print(f"  ⚠ 创建张量失败: {e}")
        print("  可能原因: MPS 设备不可用或某些操作不支持 MPS")
    
    print()
    print("=" * 60)
    print("提示:")
    print("=" * 60)
    print("1. 如果看到 '✓ Using Mac GPU (MPS) for computation'，说明正在使用 Mac GPU")
    print("2. 如果看到 'Device: mps:0'，说明张量在 Mac GPU 上")
    print("3. 运行 rama 代码时，会自动输出设备信息")
    print("4. 使用 Activity Monitor 可以查看 GPU 使用率")
    print("=" * 60)


if __name__ == '__main__':
    main()
