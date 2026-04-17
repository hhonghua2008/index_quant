#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
检查设备使用情况的工具脚本

使用方法:
    python rama/check_device.py
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def check_pytorch_device():
    """检查 PyTorch 设备可用性"""
    print("=" * 60)
    print("PyTorch 设备检查")
    print("=" * 60)
    
    try:
        import torch
        print(f"PyTorch 版本: {torch.__version__}")
        print()
    except ImportError:
        print("❌ PyTorch 未安装")
        return
    
    # 检查 MPS
    print("MPS (Mac GPU) 支持:")
    if hasattr(torch.backends, 'mps'):
        mps_available = torch.backends.mps.is_available()
        mps_built = torch.backends.mps.is_built()
        print(f"  - MPS built: {mps_built}")
        print(f"  - MPS available: {mps_available}")
        if mps_available:
            print("  ✓ Mac GPU (MPS) 可用！")
        else:
            print("  ⚠ Mac GPU (MPS) 不可用")
    else:
        print("  ⚠ PyTorch 版本不支持 MPS")
    
    print()
    
    # 检查 CUDA
    print("CUDA 支持:")
    cuda_available = torch.cuda.is_available()
    print(f"  - CUDA available: {cuda_available}")
    if cuda_available:
        print(f"  - CUDA 设备数量: {torch.cuda.device_count()}")
        print(f"  - 当前 CUDA 设备: {torch.cuda.current_device()}")
        print(f"  - CUDA 设备名称: {torch.cuda.get_device_name(0)}")
    
    print()
    
    # 测试设备选择
    print("设备自动检测测试:")
    from rama.utils.common import get_device
    
    test_cases = [
        (None, "自动检测 (None)"),
        ('auto', "自动检测 ('auto')"),
        ('mps', "显式指定 MPS"),
        ('cuda', "显式指定 CUDA"),
        ('cpu', "显式指定 CPU"),
    ]
    
    for device_input, description in test_cases:
        selected = get_device(device_input, verbose=False)
        status = "✓" if selected == device_input or (device_input in [None, 'auto'] and selected in ['mps', 'cuda', 'cpu']) else "⚠"
        print(f"  {status} {description:25s} -> {selected}")
    
    print()
    
    # 测试张量创建
    print("张量设备测试:")
    try:
        from rama.utils.common import check_tensor_device
        
        # 测试不同设备上的张量
        devices_to_test = []
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            devices_to_test.append('mps')
        if torch.cuda.is_available():
            devices_to_test.append('cuda')
        devices_to_test.append('cpu')
        
        for dev in devices_to_test:
            try:
                test_tensor = torch.zeros(10, device=dev)
                check_tensor_device(test_tensor, f"Test tensor ({dev})")
            except Exception as e:
                print(f"  ⚠ 无法在 {dev} 上创建张量: {e}")
    except Exception as e:
        print(f"  ⚠ 张量测试失败: {e}")
    
    print()
    print("=" * 60)
    print("检查完成")
    print("=" * 60)


if __name__ == '__main__':
    check_pytorch_device()
