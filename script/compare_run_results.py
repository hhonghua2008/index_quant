#!/usr/bin/env python3
"""
比较 run_dir/offline/20260212 和 run_dir/offline/20260212_backup 目录下的结果是否一致
backup: 修改前的数据; 20260212: 支持 Windows 后的数据
"""
import os
import sys
import numpy as np
import pandas as pd

def compare_npy(file1, file2, rel_path):
    """比较两个 .npy 文件"""
    try:
        a = np.load(file1, allow_pickle=True)
        b = np.load(file2, allow_pickle=True)
        if a.shape != b.shape:
            return False, f"shape 不同: {a.shape} vs {b.shape}"
        if a.dtype != b.dtype:
            return False, f"dtype 不同: {a.dtype} vs {b.dtype}"
        if np.issubdtype(a.dtype, np.floating):
            if not np.allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=True):
                diff = np.abs(a - b)
                return False, f"数值不同, max_diff={np.nanmax(diff)}"
        else:
            if not np.array_equal(a, b):
                return False, "数值不同"
        return True, "一致"
    except Exception as e:
        return False, str(e)

def compare_csv(file1, file2, rel_path):
    """比较两个 CSV 文件"""
    try:
        df1 = pd.read_csv(file1, index_col=0)
        df2 = pd.read_csv(file2, index_col=0)
        if df1.shape != df2.shape:
            return False, f"shape 不同: {df1.shape} vs {df2.shape}"
        # 数值比较，允许浮点误差
        if not np.allclose(df1.values.astype(float), df2.values.astype(float), rtol=1e-5, atol=1e-8, equal_nan=True):
            diff = np.abs(df1.values.astype(float) - df2.values.astype(float))
            return False, f"数值不同, max_diff={np.nanmax(diff)}"
        return True, "一致"
    except Exception as e:
        return False, str(e)

def compare_parquet(file1, file2, rel_path):
    """比较两个 parquet 文件"""
    try:
        df1 = pd.read_parquet(file1)
        df2 = pd.read_parquet(file2)
        if df1.shape != df2.shape:
            return False, f"shape 不同: {df1.shape} vs {df2.shape}"
        if not np.allclose(df1.select_dtypes(include=[np.number]).values,
                          df2.select_dtypes(include=[np.number]).values,
                          rtol=1e-5, atol=1e-8, equal_nan=True):
            return False, "数值不同"
        return True, "一致"
    except Exception as e:
        return False, str(e)

def compare_json_metadata(file1, file2, rel_path):
    """比较 metadata.json，忽略 upath 等路径差异"""
    import json
    try:
        with open(file1) as f:
            j1 = json.load(f)
        with open(file2) as f:
            j2 = json.load(f)
        # 关键字段：dates, tickers, data_file_date_range (不含路径)
        for key in ['dates', 'tickers', 'data_file_date_range']:
            if key in j1 and key in j2:
                v1, v2 = j1[key], j2[key]
                if isinstance(v1, list) and isinstance(v2, list):
                    if v1 != v2:
                        return False, f"{key} 不同"
                elif v1 != v2:
                    return False, f"{key} 不同"
        return True, "一致(忽略路径)"
    except Exception as e:
        return False, str(e)

def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dir_a = os.path.join(base, 'run_dir', 'offline', '20260212')
    dir_b = os.path.join(base, 'run_dir', 'offline', '20260212_backup')

    if not os.path.isdir(dir_a):
        print(f"错误: {dir_a} 不存在")
        sys.exit(1)
    if not os.path.isdir(dir_b):
        print(f"错误: {dir_b} 不存在")
        sys.exit(1)

    print("=" * 70)
    print("比较 20260212 (Windows 支持后) vs 20260212_backup (修改前)")
    print("=" * 70)

    results = []
    errors = []

    # 1. 关键 CSV
    for rel in ['holds/hold_top.csv', 'predictions/pred_daily_m/daily_m.csv', 'predictions/pred_daily_m_finance/daily_m_finance.csv']:
        f1, f2 = os.path.join(dir_a, rel), os.path.join(dir_b, rel)
        if os.path.exists(f1) and os.path.exists(f2):
            ok, msg = compare_csv(f1, f2, rel)
            results.append((rel, ok, msg))
        else:
            results.append((rel, None, "文件缺失"))

    # 2. 关键 npy (抽样比较，全量太慢)
    npy_samples = [
        'usim/dates.npy', 'usim/tickers.npy',
        'features/daily_m/features.npy', 'features/daily_label/label.npy',
        'features/daily_m_finance/features.npy',
    ]
    for rel in npy_samples:
        f1, f2 = os.path.join(dir_a, rel), os.path.join(dir_b, rel)
        if os.path.exists(f1) and os.path.exists(f2):
            ok, msg = compare_npy(f1, f2, rel)
            results.append((rel, ok, msg))
        else:
            results.append((rel, None, "文件缺失"))

    # 3. parquet
    for rel in [
        'predictions/pred_daily_m/y_pred_daily_m_0_0_14.parquet',
        'predictions/pred_daily_m_finance/y_pred_daily_m_finance_0_0_14.parquet',
    ]:
        f1, f2 = os.path.join(dir_a, rel), os.path.join(dir_b, rel)
        if os.path.exists(f1) and os.path.exists(f2):
            ok, msg = compare_parquet(f1, f2, rel)
            results.append((rel, ok, msg))
        else:
            results.append((rel, None, "文件缺失"))

    # 4. metadata.json
    for rel in ['features/daily_m/metadata.json', 'features/daily_label/metadata.json', 'features/daily_m_finance/metadata.json']:
        f1, f2 = os.path.join(dir_a, rel), os.path.join(dir_b, rel)
        if os.path.exists(f1) and os.path.exists(f2):
            ok, msg = compare_json_metadata(f1, f2, rel)
            results.append((rel, ok, msg))
        else:
            results.append((rel, None, "文件缺失"))

    # 5. 抽样 usim BaseData
    usim_samples = ['usim/BaseData/close.npy', 'usim/BaseData/open.npy', 'usim/BaseData/amount.npy']
    for rel in usim_samples:
        f1, f2 = os.path.join(dir_a, rel), os.path.join(dir_b, rel)
        if os.path.exists(f1) and os.path.exists(f2):
            ok, msg = compare_npy(f1, f2, rel)
            results.append((rel, ok, msg))
        else:
            results.append((rel, None, "文件缺失"))

    # 输出
    all_ok = True
    for rel, ok, msg in results:
        status = "✓" if ok is True else ("?" if ok is None else "✗")
        if ok is not True:
            all_ok = False
        print(f"  {status} {rel}: {msg}")

    print("=" * 70)
    if all_ok:
        print("结论: 所有比较项一致，Windows 支持修改未改变计算结果。")
    else:
        print("结论: 存在差异，请检查上述项。")
    print("=" * 70)

if __name__ == '__main__':
    main()
