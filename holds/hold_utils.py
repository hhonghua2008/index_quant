#!/usr/bin/env python3
"""holds 工具：pred 加载、路径解析、ticker 格式（不依赖 qlib）"""
import numpy as np
import pandas as pd
from pathlib import Path


def _usim_ticker_to_qlib(ticker):
    """usim 股票代码 -> qlib 格式（holds 内部用 usim，此函数仅用于兼容）"""
    if not ticker or pd.isna(ticker):
        return None
    ticker = str(ticker).strip().upper()
    if ticker.endswith('.SSE') or ticker.endswith('.SH'):
        return 'SH' + ticker.split('.')[0]
    if ticker.endswith('.SZE') or ticker.endswith('.SZ'):
        return 'SZ' + ticker.split('.')[0]
    if ticker.endswith('.BJ'):
        return 'BJ' + ticker.split('.')[0]
    return ticker.replace('.', '')


def load_pred(pred_path=None, pred_signals=None, project_root=None):
    """
    加载 pred，支持单文件或多文件加权。
    返回: DataFrame, index=日期(YYYYMMDD), columns=股票代码(usim), values=预测分数
    """
    if pred_signals:
        pred_dfs = []
        weights = []
        for s in pred_signals:
            f = s.get('file') or s.get('path')
            w = s.get('weight', 1.0)
            if not f:
                continue
            p = Path(f)
            if not p.is_absolute() and project_root:
                p = project_root / p
            df = pd.read_csv(p, index_col=0)
            df.index = df.index.astype(int)
            pred_dfs.append(df)
            weights.append(w)
        if not pred_dfs:
            raise ValueError("pred_signals 无有效文件")
        weights = np.array(weights) / np.sum(weights)
        common_idx = pred_dfs[0].index
        common_cols = pred_dfs[0].columns
        for d in pred_dfs[1:]:
            common_idx = common_idx.intersection(d.index)
            common_cols = common_cols.intersection(d.columns)
        merged = np.zeros((len(common_idx), len(common_cols)))
        for df, w in zip(pred_dfs, weights):
            aligned = df.reindex(index=common_idx, columns=common_cols).fillna(0)
            merged += aligned.values * w
        return pd.DataFrame(merged, index=common_idx, columns=common_cols)
    if not pred_path:
        raise ValueError("pred_path 或 pred_signals 必须提供")
    p = Path(pred_path)
    if not p.is_absolute() and project_root:
        p = project_root / p
    df = pd.read_csv(p, index_col=0)
    df.index = df.index.astype(int)
    return df


def _normalize_ticker_for_usim(ticker):
    """将 ticker 统一为 usim 格式，便于与 pearson 的 tickers 对齐（.SSE/.SZE/.BJ）"""
    if not ticker or pd.isna(ticker):
        return None
    t = str(ticker).strip().upper()
    if t.endswith('.SH'):
        return t.replace('.SH', '.SSE')
    if t.endswith('.SZ'):
        return t.replace('.SZ', '.SZE')
    return t


def _normalize_ticker_for_industry_match(ticker):
    """将 ticker 统一为 industry.csv 格式（如 000001.SZ, 600000.SH）便于匹配"""
    if not ticker or pd.isna(ticker):
        return None
    t = str(ticker).strip().upper()
    # SH600000 -> 600000.SH
    if t.startswith('SH') and len(t) >= 8:
        return t[2:] + '.SH'
    if t.startswith('SZ') and len(t) >= 8:
        return t[2:] + '.SZ'
    if t.startswith('BJ') and len(t) >= 8:
        return t[2:] + '.BJ'
    # 600000.SSE -> 600000.SH
    if '.SSE' in t:
        code = t.split('.')[0] if '.' in t else t.replace('SSE', '')
        return (code or t) + '.SH'
    if '.SZE' in t:
        code = t.split('.')[0] if '.' in t else t.replace('SZE', '')
        return (code or t) + '.SZ'
    if t.endswith('.SH') or t.endswith('.SZ') or t.endswith('.BJ'):
        return t
    if t.isdigit():
        return t + '.SH' if t.startswith('6') else t + '.SZ'
    return t


def resolve_paths(config, project_root):
    """解析 holds 路径：pred_path, hold_output_dir, usim_path"""
    base_dir = Path(config.get('base_dir', project_root / 'run_dir' / 'offline'))
    if not base_dir.is_absolute():
        base_dir = project_root / base_dir
    date_str = config.get('date')
    date_dir = base_dir / str(date_str) if date_str else None
    if date_dir:
        if 'pred_path' not in config or config['pred_path'] is None:
            config['pred_path'] = str(date_dir / 'predictions' / 'pred_daily_m' / 'daily_m.csv')
        if 'hold_output_dir' not in config or config['hold_output_dir'] is None:
            config['hold_output_dir'] = str(date_dir / 'holds')
        if 'usim_path' not in config or config['usim_path'] is None:
            config['usim_path'] = str(date_dir / 'usim')
    root = date_dir if date_dir else Path(project_root)
    for key in ['pred_path', 'hold_output_dir', 'usim_path', 'industry_path', 'raw_data_path']:
        if key in config and config[key]:
            p = Path(config[key])
            if not p.is_absolute():
                config[key] = str(root / str(config[key]).lstrip('./'))
    for s in config.get('pred_signals') or []:
        f = s.get('file') or s.get('path')
        if f and not Path(f).is_absolute():
            s['file' if 'file' in s else 'path'] = str(root / str(f).lstrip('./'))
