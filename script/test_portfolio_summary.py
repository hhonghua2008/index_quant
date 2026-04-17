#!/usr/bin/env python3
"""测试组合统计功能"""

import pandas as pd
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 读取回放报告
report_file = 'run_dir/offline/20260130/trade_logs/replay_report_20260130.csv'

try:
    df = pd.read_csv(report_file)
    print(f"成功读取报告文件: {report_file}")
    print(f"报告包含 {len(df)} 只股票")
    print(f"列名: {df.columns.tolist()}")
    print("\n前3行数据:")
    print(df.head(3))
    
    # 计算组合整体表现
    total_capital = df['total_amount'].sum()
    
    # 过滤有效数据
    valid_df = df[
        df['slippage_vs_vwap'].notna() & 
        df['slippage_vs_open'].notna()
    ].copy()
    
    if len(valid_df) == 0:
        print("\n警告: 没有有效的滑点数据")
    else:
        # 计算加权平均滑点
        avg_slippage_vwap = (
            (valid_df['total_amount'] * valid_df['slippage_vs_vwap']).sum() / 
            valid_df['total_amount'].sum()
        ) if valid_df['total_amount'].sum() > 0 else 0.0
        
        avg_slippage_open = (
            (valid_df['total_amount'] * valid_df['slippage_vs_open']).sum() / 
            valid_df['total_amount'].sum()
        ) if valid_df['total_amount'].sum() > 0 else 0.0
        
        # 计算其他统计指标
        total_qty = df['total_qty'].sum()
        num_stocks = len(df)
        total_trades = df['num_trades'].sum()
        avg_trades_per_stock = total_trades / num_stocks if num_stocks > 0 else 0
        
        # 输出统计信息
        print("\n" + "=" * 60)
        print("--- 组合执行报告 ---")
        print(f"交易股票数量: {num_stocks}")
        print(f"总买入金额: {total_capital:,.2f} 元")
        print(f"总买入数量: {total_qty:,} 股")
        print(f"总交易次数: {total_trades}")
        print(f"平均每只股票交易次数: {avg_trades_per_stock:.2f}")
        print(f"组合平均滑点 (vs VWAP): {avg_slippage_vwap:.4f}%")
        print(f"组合平均滑点 (vs Open): {avg_slippage_open:.4f}%")
        print("=" * 60)
        
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
