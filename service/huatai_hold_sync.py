# -*- coding: utf-8 -*-
"""
华泰 hold 同步：
1. 读取 sync_hold_dir/hold_top.csv，取最后一行 index 作为 date
2. 若 hold_dir/date/hold_top.csv 不存在或与 sync 文件不一致，则复制
3. 返回 hold_dir/date/hold_top.csv 路径
Service 独立配置，不依赖 pipeline。
"""
import os
import shutil
import hashlib
from pathlib import Path

import pandas as pd


def _file_hash(path):
    """计算文件 MD5"""
    if not path or not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_date_from_hold_csv(path):
    """从 hold_top.csv 读取最后一天的 date（index 最后一行的值）"""
    df = pd.read_csv(path, index_col=0)
    if df.empty:
        return None
    last_idx = df.index[-1]
    return str(int(last_idx)) if last_idx is not None else None


def sync_hold(sync_hold_dir, hold_dir, wait_sec=-1, logger=None):
    """
    1. 若 sync_hold_dir/hold_top.csv 不存在，轮询等待直到出现
    2. 若文件存在但与 hold_dir/date/hold_top.csv 一致（未更新），轮询等待直到文件变化
    3. 取最后一行 date，复制到 hold_dir/date/hold_top.csv，返回 (hold_path, date)
    wait_sec: -1 无限等待，0 不等待，>0 最多等 N 秒
    """
    import time

    sync_dir = Path(sync_hold_dir)
    if not sync_dir.is_absolute():
        sync_dir = Path(os.getcwd()) / sync_dir
    sync_path = sync_dir / "hold_top.csv"

    # 1. 等待文件出现
    if not sync_path.exists():
        if wait_sec == 0:
            if logger:
                logger.info(f"sync_hold_dir 中无 hold_top.csv: {sync_path}")
            return None, None
        if logger:
            logger.info(f"等待 sync_hold_dir 中的 hold_top.csv: {sync_path}")
        waited = 0
        while not sync_path.exists():
            if wait_sec > 0 and waited >= wait_sec:
                if logger:
                    logger.warning(f"等待超时 ({wait_sec}s)，hold_top.csv 未出现")
                return None, None
            time.sleep(10)
            waited += 10
        if logger:
            logger.info(f"检测到 hold_top.csv")

    # 2. 若文件已存在且与 hold_dir 中一致（未更新），则等待文件变化
    hold_base = Path(hold_dir)
    if not hold_base.is_absolute():
        hold_base = Path(os.getcwd()) / hold_base

    waited = 0
    while True:
        date_str = _get_date_from_hold_csv(str(sync_path))
        if not date_str:
            if logger:
                logger.warning("hold_top.csv 无法解析 date")
            return None, None

        dest_dir = hold_base / date_str
        dest_path = dest_dir / "hold_top.csv"
        sync_hash = _file_hash(str(sync_path))
        dest_hash = _file_hash(str(dest_path)) if dest_path.exists() else None

        if not (dest_path.exists() and sync_hash == dest_hash):
            break  # 文件是新的或已更新，继续执行

        if wait_sec == 0:
            if logger:
                logger.info(f"hold_top.csv 未更新，使用已有: {dest_path}")
            return str(dest_path), date_str

        if logger and waited == 0:
            logger.info(f"hold_top.csv 未更新，等待新文件: {sync_path}")
        if wait_sec > 0 and waited >= wait_sec:
            if logger:
                logger.warning(f"等待超时 ({wait_sec}s)，文件未更新")
            return str(dest_path), date_str
        time.sleep(10)
        waited += 10

    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(sync_path), str(dest_path))
    if logger:
        logger.info(f"已从 {sync_path} 复制到 {dest_path} (date={date_str})")
    return str(dest_path), date_str
