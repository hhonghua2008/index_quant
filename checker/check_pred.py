#!/usr/bin/env python3
"""
对比两个 pred 文件内容的一致性。
pred 文件格式：CSV，index=日期，columns=股票代码，values=预测分数
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_pred(path: Path) -> pd.DataFrame:
    """加载 pred CSV 文件"""
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df


def _resolve_path(path: Path) -> Path:
    """若路径无扩展名，尝试补全 .csv"""
    if path.suffix:
        return path
    return path.with_suffix(".csv")


def check_pred(
    path_a: Path,
    path_b: Path,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    label_a: str = None,
    label_b: str = None,
    skip_first_day: bool = True,
) -> bool:
    """
    对比两个 pred 文件的一致性。
    返回 True 表示一致，False 表示存在差异。
    """
    path_a = _resolve_path(path_a)
    path_b = _resolve_path(path_b)

    if not path_a.exists():
        print(f"[ERROR] 文件不存在: {path_a}")
        return False
    if not path_b.exists():
        print(f"[ERROR] 文件不存在: {path_b}")
        return False

    label_a = label_a or str(path_a)
    label_b = label_b or str(path_b)

    df_a = load_pred(path_a)
    df_b = load_pred(path_b)

    all_ok = True

    # 1. 检查 index (日期) 是否一致
    idx_a = set(df_a.index)
    idx_b = set(df_b.index)
    only_in_a = idx_a - idx_b
    only_in_b = idx_b - idx_a
    if only_in_a or only_in_b:
        all_ok = False
        if only_in_a:
            print(f"[DIFF] 仅存在于 A 的日期: {sorted(only_in_a)}")
        if only_in_b:
            print(f"[DIFF] 仅存在于 B 的日期: {sorted(only_in_b)}")

    # 2. 检查 columns (股票) 是否一致
    col_a = set(df_a.columns)
    col_b = set(df_b.columns)
    only_col_a = col_a - col_b
    only_col_b = col_b - col_a
    if only_col_a or only_col_b:
        all_ok = False
        if only_col_a:
            print(f"[DIFF] 仅存在于 A 的股票数量: {len(only_col_a)}")
        if only_col_b:
            print(f"[DIFF] 仅存在于 B 的股票数量: {len(only_col_b)}")

    # 3. 对齐 index 和 columns 后比较数值（默认剔除第一天）
    common_idx = sorted(idx_a & idx_b)
    common_cols = sorted(col_a & col_b)

    if skip_first_day and len(common_idx) > 1:
        common_idx = common_idx[1:]
        print(f"[INFO] 已剔除第一天，比较日期数: {len(common_idx)}")

    if not common_idx or not common_cols:
        print("[ERROR] 无共同日期或股票可比较")
        return False

    df_a_aligned = df_a.loc[common_idx, common_cols].astype(float)
    df_b_aligned = df_b.loc[common_idx, common_cols].astype(float)

    diff_mask = pd.DataFrame(
        ~np.isclose(df_a_aligned.values, df_b_aligned.values, rtol=rtol, atol=atol),
        index=df_a_aligned.index,
        columns=df_a_aligned.columns,
    )

    diff_count = int(diff_mask.sum().sum())
    if diff_count > 0:
        all_ok = False
        diff_cells = diff_mask.stack()
        diff_cells = diff_cells[diff_cells]
        n_show = min(20, len(diff_cells))
        print(f"[DIFF] 数值不一致的单元格数量: {diff_count}")
        for i, ((date, stock), _) in enumerate(diff_cells.items()):
            if i >= n_show:
                print(f"      ... 还有 {len(diff_cells) - n_show} 处差异")
                break
            v_a = df_a_aligned.loc[date, stock]
            v_b = df_b_aligned.loc[date, stock]
            print(f"      {date} {stock}: A={v_a}, B={v_b}")

    if all_ok:
        print(f"[OK] 两个 pred 文件一致")
        print(f"     共同日期: {len(common_idx)}, 共同股票: {len(common_cols)}")
    else:
        print(f"[SUMMARY] 存在差异，共同日期: {len(common_idx)}, 共同股票: {len(common_cols)}")

    return all_ok


def main():
    project_root = Path(__file__).resolve().parents[1]
    default_a = project_root / "run_dir/offline/20260212/predictions/pred_daily_m/daily_m.csv"
    default_b = project_root / "run_dir/offline/20260212_old/predictions/pred_daily_m/daily_m.csv"

    parser = argparse.ArgumentParser(description="对比两个 pred 文件内容的一致性")
    parser.add_argument(
        "path_a",
        type=str,
        nargs="?",
        default=str(default_a),
        help="第一个 pred 文件路径",
    )
    parser.add_argument(
        "path_b",
        type=str,
        nargs="?",
        default=str(default_b),
        help="第二个 pred 文件路径",
    )
    parser.add_argument("--rtol", type=float, default=1e-5, help="相对容差")
    parser.add_argument("--atol", type=float, default=1e-8, help="绝对容差")
    parser.add_argument(
        "--no-skip-first-day",
        action="store_true",
        help="不剔除第一天数据",
    )
    args = parser.parse_args()

    path_a = Path(args.path_a)
    path_b = Path(args.path_b)

    print(f"A: {path_a}")
    print(f"B: {path_b}")
    print()

    ok = check_pred(
        path_a,
        path_b,
        rtol=args.rtol,
        atol=args.atol,
        label_a="A",
        label_b="B",
        skip_first_day=not args.no_skip_first_day,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
