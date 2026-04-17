#!/usr/bin/env python3
"""
根据 hold_top.csv 估算「按目标权重调仓」时的换手率（不跑 qlib）。

逻辑对齐 backtest/hold_strategy.py::HoldBasedStrategy._normalize_hold_weights：
  - 正权重归一化后 × hold_long_ratio
  - 负权重绝对值归一化后 × hold_short_ratio（带负号）

本脚本算的是「目标权重向量」的 L1 变化率（论文里常叫 weight turnover），
**不是** pyqlib backtest 报告里的 turnover。

qlib（account.py）里:
  turnover_rate = (当日累计成交名义金额增量) / 上日账户净值
  每笔成交都会 add_turnover(trade_val)，买卖各算一笔名义金额。

因此若与 qlib 数字差一个数量级，通常来自:
  1) 定义不同（成交金额/NAV  vs  sum|Δw|）；
  2) HoldBasedStrategy 里大量标的 is_stock_tradable/get_close 失败被 skip，
     实际下单远小于「目标权重」隐含的调整量（指数转 qlib 时尤其要查）。

本脚本输出（占 NAV 的权重维度，无量纲）：
  - two_way: sum_i |w_i,t - w_i,t-1|
  - one_way: 0.5 * two_way

用法:
  python holds/scripts/analyze_hold_turnover.py \\
    --hold run_dir/index/20260331/holds/hold_top.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def effective_weights_row(
    row: dict[str, float],
    hold_long_ratio: float,
    hold_short_ratio: float,
) -> dict[str, float]:
    """与 HoldBasedStrategy._normalize_hold_weights 一致。"""
    vals: dict[str, float] = {}
    for c, v in row.items():
        if v == 0.0:
            continue
        vals[c] = float(v)

    pos = {k: v for k, v in vals.items() if v > 0}
    neg = {k: v for k, v in vals.items() if v < 0}
    out: dict[str, float] = {}
    sp = sum(pos.values())
    sn = sum(-v for v in neg.values())
    lr, sr = float(hold_long_ratio), float(hold_short_ratio)
    if sp > 0 and lr > 0:
        for k, v in pos.items():
            out[k] = (v / sp) * lr
    if sn > 0 and sr > 0:
        for k, v in neg.items():
            out[k] = -((-v) / sn) * sr
    return out


def read_hold_csv(path: Path) -> tuple[list[int], list[str], list[dict[str, float]]]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        tickers = header[1:]
        dates: list[int] = []
        rows: list[dict[str, float]] = []
        for parts in r:
            if not parts:
                continue
            d = int(parts[0])
            dates.append(d)
            row = {}
            for i, t in enumerate(tickers):
                if i + 1 >= len(parts):
                    row[t] = 0.0
                else:
                    try:
                        row[t] = float(parts[i + 1] or 0)
                    except ValueError:
                        row[t] = 0.0
            rows.append(row)
    # 按日期排序
    combined = sorted(zip(dates, rows), key=lambda x: x[0])
    dates = [x[0] for x in combined]
    rows = [x[1] for x in combined]
    return dates, tickers, rows


def vec(w: dict[str, float], cols: list[str]) -> list[float]:
    return [w.get(c, 0.0) for c in cols]


def sum_abs_diff(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def main():
    ap = argparse.ArgumentParser(description="从 hold_top.csv 估算日度换手率")
    ap.add_argument(
        "--hold",
        type=str,
        default="run_dir/index/20260331/holds/hold_top.csv",
        help="hold_top.csv 路径",
    )
    ap.add_argument("--hold-long-ratio", type=float, default=0.5, dest="long_r")
    ap.add_argument("--hold-short-ratio", type=float, default=0.5, dest="short_r")
    ap.add_argument(
        "--from-zero",
        action="store_true",
        help="首行相对「空仓」也计一日换手",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="不做 long/short 比例缩放（与回测不一致，仅对比）",
    )
    args = ap.parse_args()

    path = Path(args.hold)
    if not path.is_absolute():
        root = Path(__file__).resolve().parents[2]
        path = (root / path).resolve()
    if not path.exists():
        raise SystemExit(f"文件不存在: {path}")

    dates, all_cols, raw_rows = read_hold_csv(path)
    if not dates:
        raise SystemExit("hold 为空")

    def vec_for_row(row: dict[str, float]) -> list[float]:
        if args.raw:
            full = {c: float(row.get(c, 0) or 0) for c in all_cols}
            return vec(full, all_cols)
        w = effective_weights_row(row, args.long_r, args.short_r)
        return vec(w, all_cols)

    two_ways: list[float] = []

    if args.from_zero:
        z = [0.0] * len(all_cols)
        v1 = vec_for_row(raw_rows[0])
        two_ways.append(sum_abs_diff(z, v1))

    for i in range(1, len(dates)):
        a = vec_for_row(raw_rows[i - 1])
        b = vec_for_row(raw_rows[i])
        two_ways.append(sum_abs_diff(a, b))

    n = len(two_ways)
    mean_tw = sum(two_ways) / n if n else 0.0
    med_tw = median(two_ways)
    one_ways = [0.5 * x for x in two_ways]
    mean_ow = sum(one_ways) / n if n else 0.0
    med_ow = median(one_ways)

    print(f"hold 文件: {path}")
    print(
        f"交易日行数: {len(dates)} ；换手统计条数: {n}"
        + ("（含首日从0）" if args.from_zero else "（相邻日）")
    )
    print(f"hold_long_ratio={args.long_r}, hold_short_ratio={args.short_r}, raw={args.raw}")
    print()
    print("--- 相对 NAV 的权重变化（与回测目标权重一致）---")
    print(f"  双边换手 sum|Δw|     日均: {mean_tw*100:.4f}%  中位数: {med_tw*100:.4f}%")
    print(f"  单边换手 0.5*sum|Δw| 日均: {mean_ow*100:.4f}%  中位数: {med_ow*100:.4f}%")
    print(f"  双边累计 sum_t sum|Δw|: {sum(two_ways):.4f}")
    print()
    print("--- 与 qlib 回测里 ~1.x% 日均不一致时 ---")
    print("  · qlib = 实际成交名义额 / NAV，不是 sum|Δw|。")
    print("  · 若目标权重天天大变但 qlib 很低：看 hold_strategy 里对每只标的的")
    print("    is_stock_tradable / get_close，跳过的不会进 amount_dict。")
    print("  · 指数窄宇宙：确认 usim→qlib 后代码与行情是否齐全。")


if __name__ == "__main__":
    main()
