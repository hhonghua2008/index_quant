#!/usr/bin/env python3
"""
诊断 trader PnL 异常跳变
用法: python trader/diagnose_pnl_jump.py --config <trader_config.yaml> --hold-path <hold_top.csv>
"""
import os
import sys
import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, parent_dir)

from trader.trader import HoldAnalysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='trader 配置文件路径')
    parser.add_argument('--hold-path', type=str, default=None, help='hold 文件路径，默认从 config 读取')
    parser.add_argument('--log', type=str, default=None,
                        help='日志输出路径，默认输出到控制台')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if args.hold_path:
        config['hold_path'] = args.hold_path

    # 使用 INFO 级别以便看到 bid_info 和关键输出
    import logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger('diagnose')

    analysis = HoldAnalysis(**config, logger=logger)

    # 逐日处理并打印详细信息
    dates = sorted(analysis.shares_df['index'].unique())
    dates = [d for d in dates if analysis.config.start_date <= d <= analysis.config.end_date]

    print("\n" + "=" * 80)
    print("PnL 跳变诊断 - 逐日 capital 与持仓明细")
    print("=" * 80)
    print(f"日期范围: {analysis.config.start_date} ~ {analysis.config.end_date}")
    print(f"init_cash: {analysis.trader.account.init_cash}")
    print(f"hold 文件日期数: {len(dates)}")
    print("=" * 80)

    for i, date in enumerate(dates):
        date_shares = analysis.shares_df[analysis.shares_df['index'] == date]
        if 'weight' in date_shares.columns:
            if getattr(analysis.config, 'index_mode', False):
                date_shares = date_shares[date_shares['weight'].notna() & (date_shares['weight'] != 0)]
            else:
                date_shares = date_shares[date_shares['weight'].notna() & (date_shares['weight'] > 0)]
        else:
            date_shares = date_shares[date_shares['shares'].notna() & (date_shares['shares'] > 0)]

        if len(date_shares) == 0:
            continue

        if date >= analysis.config.end_date:
            break

        capital_before = analysis.trader.account.capital
        if getattr(analysis.config, 'index_mode', False):
            targets = analysis._build_index_targets(date, date_shares)
            if not targets:
                continue
            analysis.trader.rebalance_to_targets(date, targets)
        else:
            bid_info_list = analysis.get_bid_infos(date, date_shares)
            if len(bid_info_list) == 0:
                continue
            analysis.trader.bid(date, bid_info_list)
        account = analysis.trader.update_account(date)

        pnl_ratio = (account.capital - account.init_cash) / account.init_cash
        pos_value = account.capital - account.cash
        daily_ret = (account.capital - capital_before) / capital_before if capital_before > 0 else 0

        print(f"\n日期 {date} (第 {i+1}/{len(dates)} 天):")
        print(f"  capital: {capital_before:.2f} -> {account.capital:.2f}, 单日收益={daily_ret*100:.2f}%")
        print(f"  cash={account.cash:.2f}, 持仓市值={pos_value:.2f}")
        print(f"  pnl_ratio={pnl_ratio:.6f} ({pnl_ratio*100:.2f}%)")
        print(f"  持仓数={len(account.positions)}")

        # 若单日收益异常，打印所有持仓明细
        if abs(daily_ret) > 0.5:
            print(f"  *** 异常: 单日收益率 {daily_ret*100:.1f}% ***")
            print("  持仓明细:")
            for pos in account.positions:
                stock_info = analysis.trader.get_nextday_stock_info(date, pos.stock_id)
                val = pos.latest_price * pos.share
                print(f"    {pos.stock_id}: price={pos.latest_price:.4f}, shares={pos.share}, value={val:.2f}")
        else:
            # 正常时只打印前 3 个
            for pos in account.positions[:3]:
                val = pos.latest_price * pos.share
                print(f"    {pos.stock_id}: price={pos.latest_price:.4f}, shares={pos.share}, value={val:.2f}")

    print("\n" + "=" * 80)
    print("诊断完成。若某日 capital 或持仓市值异常跳变，请检查:")
    print("  1. 该日 usim 的 close.npy 是否有异常价格（如未复权、除权除息错误）")
    print("  2. hold_top.csv 该日的 weight 是否异常（如某只股票 weight 极大）")
    print("  3. 该日是否有 ticker 在 usim 中缺失导致索引错位")
    print("=" * 80)


if __name__ == '__main__':
    main()
