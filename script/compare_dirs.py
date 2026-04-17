#!/usr/bin/env python3
"""随机比较两个目录下相同日期相同股票的值是否一致"""
import json
import numpy as np
import random

dir1 = "/Users/hehonghua/workshop/backup_for_e2e/run_dir/offline/20260224"
dir2 = "/Users/hehonghua/workshop/backup_for_e2e/run_dir/offline/20260213"

# 选取10个可比较的文件类型
file_types = [
    ("features/daily_m/features.npy", "features/daily_m/metadata.json"),
    ("features/daily_m_finance/features.npy", "features/daily_m_finance/metadata.json"),
    ("features/daily_label/label.npy", "features/daily_label/metadata.json"),
]

# 以及 BaseData 中的一些 npy
base_data_files = ["eps.npy", "roe.npy", "close.npy", "pe.npy", "ann_distance.npy"]

def load_metadata(meta_path):
    with open(meta_path) as f:
        return json.load(f)

def compare_array_file(rel_path, meta_path1, meta_path2, n_samples=10):
    """比较带 metadata 的 array 文件（features/label）"""
    arr1 = np.load(f"{dir1}/{rel_path}", allow_pickle=True)
    arr2 = np.load(f"{dir2}/{rel_path}", allow_pickle=True)
    
    meta1 = load_metadata(f"{dir1}/{meta_path1}")
    meta2 = load_metadata(f"{dir2}/{meta_path2}")
    
    dates1 = set(meta1["dates"])
    dates2 = set(meta2["dates"])
    tickers1 = meta1["tickers"]
    tickers2 = meta2["tickers"]
    
    common_dates = sorted(dates1 & dates2)
    common_tickers = [t for t in tickers1 if t in tickers2]
    
    if not common_dates or not common_tickers:
        return f"无共同日期或股票: dates={len(common_dates)}, tickers={len(common_tickers)}"
    
    date_to_idx1 = {d: i for i, d in enumerate(meta1["dates"])}
    date_to_idx2 = {d: i for i, d in enumerate(meta2["dates"])}
    ticker_to_idx1 = {t: i for i, t in enumerate(tickers1)}
    ticker_to_idx2 = {t: i for i, t in enumerate(tickers2)}
    
    samples = random.sample(
        [(d, t) for d in common_dates for t in common_tickers],
        min(n_samples, len(common_dates) * len(common_tickers))
    )
    
    results = []
    all_match = True
    for date, ticker in samples:
        i1 = date_to_idx1[date]
        j1 = ticker_to_idx1[ticker]
        i2 = date_to_idx2[date]
        j2 = ticker_to_idx2[ticker]
        
        if arr1.ndim == 3:
            v1 = arr1[i1, j1, :]
            v2 = arr2[i2, j2, :]
        elif arr1.ndim == 2:
            v1 = arr1[i1, j1]
            v2 = arr2[i2, j2]
        else:
            v1 = arr1[i1]
            v2 = arr2[i2]
        
        match = np.allclose(v1, v2, equal_nan=True) if np.issubdtype(v1.dtype, np.floating) else np.array_equal(v1, v2)
        if not match:
            all_match = False
        results.append((date, ticker, match, v1, v2))
    
    return results, all_match

def compare_base_data(rel_path, n_samples=10):
    """比较 BaseData 中的 npy（需要 dates 和 tickers 对齐）"""
    arr1 = np.load(f"{dir1}/usim/BaseData/{rel_path}", allow_pickle=True)
    arr2 = np.load(f"{dir2}/usim/BaseData/{rel_path}", allow_pickle=True)
    
    # 从 dates.npy 和 tickers.npy 获取索引
    td1 = np.load(f"{dir1}/usim/dates.npy", allow_pickle=True)
    td2 = np.load(f"{dir2}/usim/dates.npy", allow_pickle=True)
    tk1 = np.load(f"{dir1}/usim/tickers.npy", allow_pickle=True).tolist()
    tk2 = np.load(f"{dir2}/usim/tickers.npy", allow_pickle=True).tolist()
    
    common_dates = sorted(set(td1) & set(td2))
    common_tickers = [t for t in tk1 if t in tk2]
    
    if not common_dates or not common_tickers:
        return f"无共同日期或股票"
    
    date_to_idx1 = {d: i for i, d in enumerate(td1)}
    date_to_idx2 = {d: i for i, d in enumerate(td2)}
    ticker_to_idx1 = {t: i for i, t in enumerate(tk1)}
    ticker_to_idx2 = {t: i for i, t in enumerate(tk2)}
    
    samples = random.sample(
        [(d, t) for d in common_dates for t in common_tickers],
        min(n_samples, len(common_dates) * len(common_tickers))
    )
    
    results = []
    all_match = True
    for date, ticker in samples:
        i1, j1 = date_to_idx1[date], ticker_to_idx1[ticker]
        i2, j2 = date_to_idx2[date], ticker_to_idx2[ticker]
        v1, v2 = arr1[i1, j1], arr2[i2, j2]
        match = np.isclose(v1, v2, equal_nan=True) if np.issubdtype(type(v1), np.floating) else v1 == v2
        if not match:
            all_match = False
        results.append((date, ticker, match, v1, v2))
    
    return results, all_match

def main():
    random.seed(42)
    print("=" * 60)
    print("随机比较 20260224 vs 20260213 目录下相同日期相同股票的值")
    print("=" * 60)
    
    for rel_path, meta_path in file_types:
        print(f"\n【{rel_path}】")
        try:
            res = compare_array_file(rel_path, meta_path, meta_path, n_samples=10)
            if isinstance(res, str):
                print(res)
            else:
                results, all_match = res
                for date, ticker, match, v1, v2 in results:
                    status = "✓ 一致" if match else "✗ 不一致"
                    print(f"  {date} {ticker}: {status}")
                    if not match and hasattr(v1, 'shape') and v1.size <= 5:
                        print(f"    dir1: {v1}")
                        print(f"    dir2: {v2}")
                print(f"  汇总: {'全部一致' if all_match else '存在不一致'}")
        except Exception as e:
            print(f"  错误: {e}")
    
    print("\n【BaseData 随机字段】")
    for fname in random.sample(base_data_files, min(3, len(base_data_files))):
        print(f"\n  BaseData/{fname}")
        try:
            res = compare_base_data(fname, n_samples=10)
            if isinstance(res, str):
                print(f"    {res}")
            else:
                results, all_match = res
                for date, ticker, match, v1, v2 in results:
                    status = "✓ 一致" if match else "✗ 不一致"
                    print(f"    {date} {ticker}: {status} (v1={v1}, v2={v2})")
                print(f"    汇总: {'全部一致' if all_match else '存在不一致'}")
        except Exception as e:
            print(f"    错误: {e}")

if __name__ == "__main__":
    main()
