#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
测试 GPU 使用情况的脚本

这个脚本会创建一个持续使用 GPU 的计算任务，方便在 Activity Monitor 中观察
"""

import sys
import os
import time

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_gpu_usage():
    """测试 GPU 使用情况"""
    try:
        import torch
        from rama.utils.common import get_device, check_tensor_device
        
        print("=" * 60)
        print("GPU 使用测试")
        print("=" * 60)
        print()
        
        # 获取设备
        device = get_device('auto', verbose=True)
        print()
        
        if device != 'mps':
            print(f"⚠ 警告: 当前设备是 {device}，不是 MPS (Mac GPU)")
            print("   如果配置了 'auto'，应该自动选择 MPS")
            print("   请检查配置或系统环境")
            return
        
        print("开始 GPU 计算测试...")
        print("请在 Activity Monitor 的 GPU History 窗口中观察 GPU 使用率")
        print("按 Ctrl+C 停止测试")
        print()
        
        # 创建较大的张量并进行持续计算
        size = 5000
        print(f"创建 {size}x{size} 的张量在 {device} 上...")
        a = torch.randn(size, size, device=device)
        b = torch.randn(size, size, device=device)
        
        check_tensor_device(a, "张量 A")
        check_tensor_device(b, "张量 B")
        print()
        
        print("开始持续计算（约 30 秒）...")
        print("观察 Activity Monitor 的 GPU History 窗口")
        print()
        
        start_time = time.time()
        iteration = 0
        
        try:
            while time.time() - start_time < 30:  # 运行 30 秒
                # 执行矩阵乘法（GPU 密集型操作）
                c = torch.matmul(a, b)
                # 执行一些其他计算
                result = torch.sum(c ** 2)
                
                iteration += 1
                if iteration % 10 == 0:
                    elapsed = time.time() - start_time
                    print(f"  已运行 {elapsed:.1f} 秒，完成 {iteration} 次迭代")
                    print(f"  当前结果: {result.item():.2f}")
                    print(f"  张量设备: {c.device}")
                    print()
                
                # 短暂休息，避免过度占用
                time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n用户中断测试")
        
        print()
        print("=" * 60)
        print("测试完成")
        print("=" * 60)
        print()
        print("如果 GPU History 窗口中的 GPU 使用率上升了，说明 GPU 正在工作")
        print("如果 GPU 使用率始终为 0%，可能的原因：")
        print("  1. 张量太小，计算量不足以让 GPU 工作")
        print("  2. 某些操作不支持 MPS，自动回退到 CPU")
        print("  3. PyTorch MPS 后端的问题")
        
    except ImportError:
        print("❌ PyTorch 未安装")
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    test_gpu_usage()
