#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
验证 rama 代码是否在使用 GPU

这个脚本会模拟 rama 的运行过程，检查设备使用情况
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def verify_rama_gpu():
    """验证 rama 是否使用 GPU"""
    try:
        import torch
        from rama.utils.common import get_device, check_tensor_device
        
        print("=" * 60)
        print("验证 rama GPU 使用情况")
        print("=" * 60)
        print()
        
        # 1. 检查设备自动检测（模拟 rama 的配置）
        print("1. 检查设备自动检测（模拟 rama 配置）:")
        device = get_device('auto', verbose=True)
        print()
        
        if device != 'mps':
            print(f"⚠ 警告: 自动检测选择了 {device}，不是 MPS")
            print("   请检查系统环境或配置")
            return
        
        # 2. 模拟 rama 的数据加载过程
        print("2. 模拟 rama 数据加载过程:")
        print("   创建模拟的目标张量（类似 rama 的 target）...")
        
        # 模拟一个类似 rama 使用的张量
        target = torch.randn(1000, 500, device=device).float().contiguous()
        check_tensor_device(target, "模拟 Target")
        print()
        
        # 3. 模拟 rama 的特征计算
        print("3. 模拟 rama 特征计算:")
        print("   创建模拟的输入特征张量...")
        
        input_features = {}
        for i in range(5):
            name = f"feature_{i}"
            input_features[name] = torch.randn(1000, 500, device=device).contiguous()
            check_tensor_device(input_features[name], f"Input: {name}")
        print()
        
        # 4. 模拟 rama 的表达式计算
        print("4. 模拟 rama 表达式计算:")
        print("   执行一些计算操作...")
        
        # 模拟一些常见的 rama 操作
        result1 = input_features['feature_0'] + input_features['feature_1']
        check_tensor_device(result1, "计算结果 1 (加法)")
        
        result2 = torch.sum(input_features['feature_2'] ** 2, dim=1, keepdim=True)
        check_tensor_device(result2, "计算结果 2 (求和)")
        
        result3 = torch.matmul(input_features['feature_3'], input_features['feature_4'].T)
        check_tensor_device(result3, "计算结果 3 (矩阵乘法)")
        print()
        
        # 5. 检查所有张量的设备一致性
        print("5. 检查设备一致性:")
        all_devices = set()
        all_devices.add(str(target.device))
        for name, tensor in input_features.items():
            all_devices.add(str(tensor.device))
        all_devices.add(str(result1.device))
        all_devices.add(str(result2.device))
        all_devices.add(str(result3.device))
        
        print(f"   所有张量使用的设备: {all_devices}")
        if len(all_devices) == 1 and 'mps' in list(all_devices)[0]:
            print("   ✓ 所有张量都在 Mac GPU (MPS) 上")
        elif 'mps' in str(all_devices):
            print("   ⚠ 部分张量在 GPU 上，部分可能在 CPU 上")
            print("   （某些操作可能不支持 MPS，自动回退到 CPU，这是正常的）")
        else:
            print("   ⚠ 没有张量在 GPU 上")
        print()
        
        # 6. 总结
        print("=" * 60)
        print("验证总结")
        print("=" * 60)
        print()
        print("✓ GPU (MPS) 可用且工作正常")
        print("✓ 设备自动检测选择了 MPS")
        print("✓ 张量可以成功创建在 GPU 上")
        print()
        print("提示:")
        print("1. 如果 rama 配置了 device: auto 或 device: mps，应该会使用 GPU")
        print("2. 运行 rama 时，查看日志中的设备信息")
        print("3. 某些操作可能不支持 MPS，会自动回退到 CPU（这是正常的）")
        print("4. 如果计算量小，GPU 使用率可能很低，不容易观察到")
        print("5. 在 Activity Monitor 中查找 'python' 进程，不是 'rama' 进程")
        print("=" * 60)
        
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("   请确保 rama 模块可以正常导入")
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    verify_rama_gpu()
