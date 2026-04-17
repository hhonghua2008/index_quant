#!/usr/bin/env python3
"""比较两个 sig2hold 目录下 hold_top.csv，看相同日期下不为0的股票是否一致。

运行需使用带 pandas 的环境，例如:
  conda run -n pytorch_env python script/compare_hold_csv.py
"""
import pandas as pd
import sys
from pathlib import Path

def load_nonzero_stocks_by_date(csv_path):
    """读取 CSV，返回 {date: set(股票代码)}，只包含值不为0的股票。"""
    df = pd.read_csv(csv_path, index_col=0)
    # 确保 index 是日期字符串
    df.index = df.index.astype(str)
    result = {}
    for date in df.index:
        row = df.loc[date]
        # 值不为0的列（股票）
        nonzero = set(row[row != 0].index.tolist())
        result[date] = nonzero
    return result

def main():
    base = Path(__file__).resolve().parent.parent
    path1 = base / "run_dir/offline/20260209/sig2hold/hold_top.csv"
    path2 = base / "run_dir/offline/20260206/sig2hold/hold_top.csv"

    for p in (path1, path2):
        if not p.exists():
            print(f"文件不存在: {p}")
            sys.exit(1)

    d1 = load_nonzero_stocks_by_date(path1)
    d2 = load_nonzero_stocks_by_date(path2)

    common_dates = sorted(set(d1.keys()) & set(d2.keys()))
    print(f"20260209 独有日期数: {len(d1) - len(common_dates)}")
    print(f"20260206 独有日期数: {len(d2) - len(common_dates)}")
    print(f"共同日期数: {len(common_dates)}")
    if not common_dates:
        print("没有共同日期，无法比较。")
        return

    only_in_1 = []   # 日期 -> (仅在20260209的股票, 仅在20260206的股票)
    only_in_2 = []
    for date in common_dates:
        s1, s2 = d1[date], d2[date]
        only1 = s1 - s2
        only2 = s2 - s1
        if only1 or only2:
            only_in_1.append((date, only1, only2))

    if not only_in_1:
        print("\n结论: 所有共同日期下，不为0的股票集合完全一致。")
        return

    print(f"\n有差异的日期数: {len(only_in_1)}")
    # 只展示前20个日期的差异详情
    show = only_in_1[:20]
    for date, only_in_20260209, only_in_20260206 in show:
        print(f"\n日期 {date}:")
        if only_in_20260209:
            print(f"  仅在 20260209 中非0: {sorted(only_in_20260209)[:30]}{'...' if len(only_in_20260209) > 30 else ''} (共{len(only_in_20260209)}只)")
        if only_in_20260206:
            print(f"  仅在 20260206 中非0: {sorted(only_in_20260206)[:30]}{'...' if len(only_in_20260206) > 30 else ''} (共{len(only_in_20260206)}只)")
    if len(only_in_1) > 20:
        print(f"\n... 还有 {len(only_in_1) - 20} 个日期有差异，未全部打印。")
    print("\n结论: 相同日期下不为0的股票在两个 run 中不完全一致。")

if __name__ == "__main__":
    main()
