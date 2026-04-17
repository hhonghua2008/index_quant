#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
设备性能对比工具

比较 CPU 和 GPU (MPS) 的性能差异
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def benchmark_operations():
    """对比不同操作的性能"""
    try:
        import torch
        from rama.utils.common import get_device
        
        print("=" * 60)
        print("设备性能对比测试")
        print("=" * 60)
        print()
        
        # 测试不同大小的张量
        sizes = [
            (100, 100, "小张量"),
            (1000, 1000, "中等张量"),
            (5000, 5000, "大张量"),
        ]
        
        operations = [
            ("矩阵乘法", lambda a, b: torch.matmul(a, b)),
            ("元素运算", lambda a, b: (a ** 2 + b ** 2) ** 0.5),
            ("求和", lambda a, b: torch.sum(a + b)),
            ("均值", lambda a, b: torch.mean(a + b)),
        ]
        
        results = {}
        
        for size_name, (h, w, desc) in enumerate(sizes):
            print(f"\n测试 {desc} ({h}x{w}):")
            print("-" * 60)
            
            for op_name, op_func in operations:
                # CPU 测试
                a_cpu = torch.randn(h, w)
                b_cpu = torch.randn(h, w)
                
                # 预热
                _ = op_func(a_cpu, b_cpu)
                torch.mps.synchronize() if hasattr(torch, 'mps') else None
                
                start = time.time()
                for _ in range(10):
                    _ = op_func(a_cpu, b_cpu)
                cpu_time = (time.time() - start) / 10
                
                # GPU 测试（如果可用）
                if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    a_gpu = torch.randn(h, w, device='mps')
                    b_gpu = torch.randn(h, w, device='mps')
                    
                    # 预热
                    _ = op_func(a_gpu, b_gpu)
                    torch.mps.synchronize()
                    
                    start = time.time()
                    for _ in range(10):
                        _ = op_func(a_gpu, b_gpu)
                    torch.mps.synchronize()
                    gpu_time = (time.time() - start) / 10
                    
                    speedup = cpu_time / gpu_time if gpu_time > 0 else 0
                    status = "✓ GPU更快" if speedup > 1.1 else "⚠ CPU更快" if speedup < 0.9 else "≈ 相当"
                    
                    print(f"  {op_name:15s} | CPU: {cpu_time*1000:6.2f}ms | GPU: {gpu_time*1000:6.2f}ms | {speedup:5.2f}x | {status}")
                    
                    key = f"{desc}_{op_name}"
                    results[key] = {
                        'cpu': cpu_time,
                        'gpu': gpu_time,
                        'speedup': speedup
                    }
                else:
                    print(f"  {op_name:15s} | CPU: {cpu_time*1000:6.2f}ms | GPU: 不可用")
        
        print()
        print("=" * 60)
        print("总结")
        print("=" * 60)
        
        # 统计
        gpu_faster = sum(1 for r in results.values() if r['speedup'] > 1.1)
        cpu_faster = sum(1 for r in results.values() if r['speedup'] < 0.9)
        similar = len(results) - gpu_faster - cpu_faster
        
        print(f"GPU 更快: {gpu_faster} 个操作")
        print(f"CPU 更快: {cpu_faster} 个操作")
        print(f"性能相当: {similar} 个操作")
        print()
        
        avg_speedup = sum(r['speedup'] for r in results.values()) / len(results) if results else 0
        print(f"平均加速比: {avg_speedup:.2f}x")
        print()
        
        if avg_speedup < 0.9:
            print("⚠ 建议: GPU 性能不如 CPU，建议使用 CPU")
            print("   可能原因:")
            print("   1. 张量太小，GPU 优势不明显")
            print("   2. macOS 版本较低，很多操作不支持 MPS")
            print("   3. 数据传输开销大于计算收益")
        elif avg_speedup > 1.1:
            print("✓ 建议: GPU 性能更好，建议使用 GPU")
        else:
            print("≈ 建议: GPU 和 CPU 性能相当，可以任选")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    benchmark_operations()
