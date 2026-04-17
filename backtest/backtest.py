#!/usr/bin/env python3
"""
回测模块：从 hold 文件读取目标持仓，用 qlib HoldBasedStrategy 跑 PnL
用法: python backtest/backtest.py --config ./yamls/backtest/backtest.yaml

兼容开关：
- clean_qlib_features_before_convert: true 时删除 qlib/features 并强制 usim->qlib 重转。
"""
import os
import sys
import json
import argparse
import yaml
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
backtest_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(backtest_dir))


class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            if s:
                s.write(data)
                s.flush()
    def flush(self):
        for s in self.streams:
            if s:
                s.flush()


def resolve_paths(config, project_root):
    base_dir = Path(config.get('base_dir', project_root / 'run_dir' / 'offline'))
    if not base_dir.is_absolute():
        base_dir = Path(project_root) / base_dir
    date_str = config.get('date')
    date_dir = base_dir / str(date_str) if date_str else None
    if date_dir:
        if 'usim_path' not in config or config['usim_path'] is None:
            config['usim_path'] = str(date_dir / 'usim')
        if 'qlib_dir' not in config or config['qlib_dir'] is None:
            config['qlib_dir'] = str(date_dir / 'holds' / 'qlib')
        if 'output_dir' not in config or config['output_dir'] is None:
            config['output_dir'] = str(date_dir / 'holds')
        if 'hold_path' not in config or config['hold_path'] is None:
            config['hold_path'] = str(date_dir / 'holds' / 'hold_top.csv')
    root = date_dir if date_dir else Path(project_root)
    for key in ['usim_path', 'qlib_dir', 'output_dir', 'hold_path']:
        if key in config and config[key]:
            p = Path(config[key])
            if not p.is_absolute():
                config[key] = str(Path(root) / str(config[key]).lstrip('./'))


def _run_usim_to_qlib(usim_path, qlib_dir, config):
    from usim_to_qlib import convert_usim_to_qlib_direct, add_benchmark_from_tushare
    usim_path = Path(usim_path)
    if not usim_path.exists():
        raise FileNotFoundError(f'USIM path not found: {usim_path}')
    qlib_dir = Path(qlib_dir)
    qlib_dir.mkdir(parents=True, exist_ok=True)
    n_days, n_tickers, field_names = convert_usim_to_qlib_direct(
        usim_path, qlib_dir, fields_include=config.get('fields'),
        start_date=config.get('start_date'), end_date=config.get('end_date')
    )
    print(f'[usim->qlib] {n_days} days, {n_tickers} tickers, fields: {field_names}')
    if config.get('add_benchmark', True) and config.get('benchmark'):
        codes = [config['benchmark']] if isinstance(config.get('benchmark'), str) else config.get('benchmark', [])
        try:
            add_benchmark_from_tushare(qlib_dir, codes,
                start_date=config.get('start_date'), end_date=config.get('end_date'))
            print(f'[usim->qlib] Added benchmark: {codes}')
        except Exception as e:
            print(f'[usim->qlib] Warning: {e}')


def _normalize_split_dates(raw):
    """YAML 可为 split_date: 20251231 或 [20251231, 20260301]。"""
    if raw is None:
        return []
    if isinstance(raw, (int, float)):
        return [int(raw)]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        return [int(s.replace('-', ''))]
    return [int(d) for d in raw]


def _build_segments(config):
    """根据 split_date 将 [start_date, end_date] 切割成多段。
    split_date: [20251231] -> 段1: [start_date, 20251231], 段2: [20260101, end_date]
    split_date: [20250630, 20251231] -> 段1: [start_date, 20250630], 段2: [20250701, 20251231], 段3: [20260101, end_date]
    """
    start_date = config.get('start_date')
    end_date = config.get('end_date')
    split_dates = _normalize_split_dates(config.get('split_date'))
    if not split_dates:
        return None  # 不切分，整段回测
    if not start_date or not end_date:
        return None
    split_dates = sorted(split_dates)
    segments = []
    seg_start = start_date
    for sd in split_dates:
        if seg_start <= sd <= end_date:
            segments.append((seg_start, sd))
            # 下一段从 sd 的下一个自然日开始
            y, m, d = sd // 10000, (sd % 10000) // 100, sd % 100
            from datetime import date, timedelta
            dt = date(y, m, d) + timedelta(days=1)
            seg_start = dt.year * 10000 + dt.month * 100 + dt.day
    if seg_start <= end_date:
        segments.append((seg_start, end_date))
    return segments if len(segments) > 1 else None


def _run_qlib_backtest(qlib_dir, output_dir, config, segment=None):
    """运行单段回测。segment=(seg_start, seg_end) 为 8 位整数日期，如 (20250101, 20251231)。"""
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.contrib.evaluate import backtest_daily
    except ImportError as e:
        raise ImportError("qlib not installed. Run: pip install pyqlib") from e
    from hold_strategy import HoldBasedStrategy
    from short_position import register_shortable_position

    register_shortable_position()

    hold_path = config.get('hold_path')
    hold_df = config.get('hold_df')
    if hold_df is None and (not hold_path or not Path(hold_path).exists()):
        raise ValueError("hold_path 或 hold_df 必须提供且有效")
    if hold_df is None:
        hold_df = pd.read_csv(hold_path, index_col=0)
    hold_df = hold_df.copy()
    hold_df.index = hold_df.index.astype(int)

    if segment:
        seg_start, seg_end = segment
        hold_df = hold_df[(hold_df.index >= seg_start) & (hold_df.index <= seg_end)]
        if hold_df.empty:
            print(f"  [segment {seg_start}-{seg_end}] 无持仓数据，跳过")
            return None
        from datetime import date, timedelta
        ds = date(seg_start // 10000, (seg_start % 10000) // 100, seg_start % 100)
        de = date(seg_end // 10000, (seg_end % 10000) // 100, seg_end % 100)
        start_time = (ds + timedelta(days=1)).strftime('%Y-%m-%d')
        end_time = (de + timedelta(days=1)).strftime('%Y-%m-%d')
    else:
        hold_dates = sorted(hold_df.index)
        first_hold_ts = pd.Timestamp(str(hold_dates[0])[:4] + '-' + str(hold_dates[0])[4:6] + '-' + str(hold_dates[0])[6:8])
        last_hold_ts = pd.Timestamp(str(hold_dates[-1])[:4] + '-' + str(hold_dates[-1])[4:6] + '-' + str(hold_dates[-1])[6:8])
        start_time = (first_hold_ts + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        end_time = (last_hold_ts + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        if config.get('start_date'):
            start_time = f"{config['start_date']//10000}-{(config['start_date']%10000)//100:02d}-{config['start_date']%100:02d}"
        if config.get('end_date'):
            end_time = f"{config['end_date']//10000}-{(config['end_date']%10000)//100:02d}-{config['end_date']%100:02d}"

    qlib.init(provider_uri=str(qlib_dir), region=REG_CN)
    from qlib.data import D
    cal = D.calendar(freq='day')
    cal_start = pd.Timestamp(cal[0]).strftime('%Y-%m-%d')
    cal_end = pd.Timestamp(cal[-2]).strftime('%Y-%m-%d')
    start_time = max(start_time, cal_start)
    end_time = min(end_time, cal_end)
    if start_time > end_time:
        raise ValueError(f"回测日期无效: {start_time} ~ {end_time}")

    seg_suffix = f"_{segment[0]}_{segment[1]}" if segment else ""

    strategy = HoldBasedStrategy(
        hold_path=None,
        hold_df=hold_df,
        risk_degree=config.get('risk_degree', 1.0),
        hold_long_ratio=float(config.get('hold_long_ratio', 1.0)),
        hold_short_ratio=float(config.get('hold_short_ratio', 0.0)),
    )
    init_cash = config.get('init_cash', 1000000)
    benchmark = config.get('benchmark', 'SH000300')
    exchange_kwargs = {
        'deal_price': config.get('deal_price', 'close'),
        'open_cost': config.get('trade_fee', 0.001),
        'close_cost': config.get('trade_fee', 0.001) + config.get('sell_tax', 0.001),
        'min_cost': 5,
    }
    if config.get('limit_threshold') is not None:
        exchange_kwargs['limit_threshold'] = config['limit_threshold']

    report, _ = backtest_daily(
        start_time=start_time, end_time=end_time,
        strategy=strategy, benchmark=benchmark, account=init_cash,
        exchange_kwargs=exchange_kwargs,
        pos_type='ShortablePosition',
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if report is not None and not report.empty:
        dates = pd.to_datetime(report.index)
        capital = report['account'].values if 'account' in report.columns else (init_cash * (1 + report['return']).cumprod()).values
        pd.DataFrame({'date': dates.strftime('%Y%m%d').astype(int), 'capital': capital, 'pnl_ratio': report['return'].values}).to_csv(output_dir / f'daily_capital{seg_suffix}.csv', index=False)
        report.to_csv(output_dir / f'backtest_report{seg_suffix}.csv')

    final_capital = float(report['account'].iloc[-1]) if report is not None and len(report) > 0 and 'account' in report.columns else init_cash
    total_return = (final_capital - init_cash) / init_cash if init_cash > 0 else 0.0
    account_series = report['account'] if report is not None and 'account' in report.columns else pd.Series([init_cash])
    max_drawdown = float((account_series / account_series.expanding().max() - 1).min()) if len(account_series) > 0 else 0.0
    total_turnover = float(report['total_turnover'].iloc[-1]) if report is not None and len(report) > 0 and 'total_turnover' in report.columns else 0.0
    total_cost = float(report['total_cost'].iloc[-1]) if report is not None and len(report) > 0 and 'total_cost' in report.columns else 0.0
    avg_daily_turnover = float(report['turnover'].mean()) * 100 if report is not None and 'turnover' in report.columns else 0.0

    summary = {
        'init_cash': init_cash,
        'strategy': 'HoldBasedStrategy',
        'hold_path': config.get('hold_path', ''),
        'hold_long_ratio': float(config.get('hold_long_ratio', 1.0)),
        'hold_short_ratio': float(config.get('hold_short_ratio', 0.0)),
        'start_date': start_time.replace('-', ''), 'end_date': end_time.replace('-', ''),
        'total_return': total_return, 'total_return_pct': total_return * 100,
        'max_drawdown': max_drawdown, 'max_drawdown_pct': max_drawdown * 100,
        'trading_days': len(report) if report is not None else 0, 'final_capital': final_capital,
        'total_turnover': total_turnover, 'total_cost': total_cost,
        'avg_daily_turnover_pct': avg_daily_turnover, 'cost_ratio_pct': total_cost / init_cash * 100 if init_cash > 0 else 0,
    }
    summary_path = output_dir / f'backtest_summary{seg_suffix}.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    seg_label = f" [{segment[0]}-{segment[1]}]" if segment else ""
    print('\n' + '=' * 50)
    print(f'Portfolio Analysis (qlib){seg_label}')
    print('=' * 50)
    print(f"  总收益率(扣费后): {summary['total_return_pct']:.2f}%")
    print(f"  最大回撤: {summary['max_drawdown_pct']:.2f}%")
    print(f"  交易天数: {summary['trading_days']}")
    print(f"  最终资产: {summary['final_capital']:,.0f}")
    print('\n' + '=' * 50)
    print(f'Order Analysis (qlib){seg_label}')
    print('=' * 50)
    print(f"  累计换手额: {summary['total_turnover']:,.0f}")
    print(f"  累计交易成本: {summary['total_cost']:,.2f}")
    print(f"  日均换手率: {summary['avg_daily_turnover_pct']:.2f}%")
    print(f"  成本占初始资金: {summary['cost_ratio_pct']:.2f}%")
    print('=' * 50)
    return summary


def run(config, hold_df=None, log_path=None):
    """供 pipeline 调用"""
    resolve_paths(config, project_root)
    if hold_df is not None:
        config = dict(config)
        config['hold_df'] = hold_df
    base_dir = Path(config.get('base_dir', project_root / 'run_dir' / 'offline'))
    if not base_dir.is_absolute():
        base_dir = project_root / base_dir
    date_str = config.get('date')
    date_dir = base_dir / str(date_str) if date_str else None
    usim_path = config.get('usim_path') or (str(date_dir / 'usim') if date_dir else None)
    qlib_dir = config.get('qlib_dir') or (str(date_dir / 'holds' / 'qlib') if date_dir else None)
    output_dir = config.get('output_dir') or (str(date_dir / 'holds') if date_dir else None)
    hold_path = config.get('hold_path') or (str(date_dir / 'holds' / 'hold_top.csv') if date_dir else None)
    if not all([usim_path, qlib_dir, output_dir]):
        raise ValueError("config 需包含 usim_path, qlib_dir, output_dir")
    usim_path = Path(usim_path)
    qlib_dir = Path(qlib_dir)
    output_dir = Path(output_dir)
    if not usim_path.is_absolute():
        usim_path = project_root / usim_path
    if not qlib_dir.is_absolute():
        qlib_dir = project_root / qlib_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_path or str(output_dir / 'backtest.log')
    if os.path.dirname(log_path):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    _log_file = open(log_path, 'w', encoding='utf-8')
    _orig_stdout = sys.stdout
    sys.stdout = _Tee(_orig_stdout, _log_file)
    try:
        print(f'[backtest] hold_df={"in-memory" if hold_df is not None else "from file"}')
        print(f'  qlib_dir: {qlib_dir}')
        print(f'  output_dir: {output_dir}')
        force_usim_to_qlib = bool(config.get('clean_qlib_features_before_convert'))
        if force_usim_to_qlib:
            feat_dir = qlib_dir / 'features'
            if feat_dir.is_dir():
                print(
                    f'\n[Step 1] clean_qlib_features_before_convert: 删除 {feat_dir}，随后从 usim 重写 qlib 特征'
                )
                import shutil
                shutil.rmtree(feat_dir)
            else:
                print(
                    f'\n[Step 1] clean_qlib_features_before_convert: {feat_dir} 不存在，仍将执行 usim->qlib 以补全特征'
                )
        need_usim_to_qlib = (not qlib_dir.exists()) or force_usim_to_qlib
        if need_usim_to_qlib:
            print('\n[Step 1] usim -> qlib conversion...')
            _run_usim_to_qlib(str(usim_path), str(qlib_dir), config)
        else:
            print('\n[Step 1] qlib 数据已存在，跳过 usim->qlib 转换')
        print('\n[Step 2] qlib backtest...')
        segments = _build_segments(config)
        if segments:
            print(f'  按 split_date 切分为 {len(segments)} 段（每段独立 qlib 回测、初始资金均为 init_cash）')
            all_summaries = []
            for seg in segments:
                summary = _run_qlib_backtest(str(qlib_dir), str(output_dir), config, segment=seg)
                if summary:
                    all_summaries.append({'segment': [seg[0], seg[1]], **summary})
            if all_summaries:
                with open(output_dir / 'backtest_summary.json', 'w', encoding='utf-8') as f:
                    json.dump({'segments': all_summaries}, f, indent=2, ensure_ascii=False)
                print('\n' + '=' * 50)
                print('各段收益率汇总（扣费后）')
                print('=' * 50)
                for s in all_summaries:
                    lo, hi = s['segment']
                    print(
                        f"  {lo}–{hi}: 总收益 {s['total_return_pct']:.2f}% | "
                        f"最大回撤 {s['max_drawdown_pct']:.2f}% | 交易日 {s['trading_days']}"
                    )
                print('=' * 50)
        else:
            if _normalize_split_dates(config.get('split_date')):
                print(
                    '  [回测] split_date 已配置但落在 [start_date,end_date] 外或仅得到一段，'
                    '按整段 hold 区间回测一次。'
                )
            else:
                print(
                    '  [回测] 未配置 split_date，整段一次回测。'
                    '分段请在 yaml 中设置 split_date（整数或列表），例如 split_date: [20251231]'
                )
            _run_qlib_backtest(str(qlib_dir), str(output_dir), config)
    finally:
        sys.stdout = _orig_stdout
        _log_file.close()


def main():
    parser = argparse.ArgumentParser(description='Hold 回测')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--log', type=str, default=None)
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
    resolve_paths(config, project_root)
    run(config, log_path=args.log)


if __name__ == '__main__':
    main()
