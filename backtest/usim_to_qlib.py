#!/usr/bin/env python3
"""
USIM 数据转 Qlib 格式模块

将 usim 目录的 .npy 数据转换为 qlib 可用的格式。
由 backtest 自动调用，也可单独运行:

    python backtest/usim_to_qlib.py --config ./yamls/backtest/backtest.yaml

输出目录: run_dir/offline/YYYYMMDD/holds/qlib/
  - calendars/day.txt
  - instruments/all.txt
  - features/<symbol>/*.day.bin
  - csv/ (可选，用于 qlib dump_bin 的中间 CSV)
"""

import os
import sys
import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


def usim_ticker_to_qlib(ticker):
    """usim (Tushare) 股票/指数代码 -> qlib 格式"""
    if not ticker or pd.isna(ticker):
        return None
    ticker = str(ticker).strip().upper()
    if ticker.endswith('.SSE') or ticker.endswith('.SH'):
        return 'SH' + ticker.split('.')[0]
    if ticker.endswith('.SZE') or ticker.endswith('.SZ'):
        return 'SZ' + ticker.split('.')[0]
    if ticker.endswith('.BJ'):
        return 'BJ' + ticker.split('.')[0]
    # 中证等指数常见 ts_code：931643.CSI → qlib 侧用 SH 前缀 + 6 位代码（与 features 目录命名一致）
    if ticker.endswith('.CSI'):
        code = ticker.split('.')[0]
        if code.isdigit() and len(code) == 6:
            return 'SH' + code
    return ticker.replace('.', '')


def load_usim_data(usim_path):
    """加载 usim 数据"""
    usim_path = Path(usim_path)
    dates = np.load(usim_path / 'dates.npy', allow_pickle=True)
    tickers = np.load(usim_path / 'tickers.npy', allow_pickle=True)

    base_data_path = usim_path / 'BaseData'
    fields = {}
    field_files = {
        'open': 'open.npy',
        'high': 'high.npy',
        'low': 'low.npy',
        'close': 'close.npy',
        'volume': 'vol.npy',   # qlib 用 volume，usim 用 vol
    }
    # adj_factor 可选，qlib 用 factor
    if (base_data_path / 'adj_factor.npy').exists():
        field_files['factor'] = 'adj_factor.npy'

    for qlib_name, fname in field_files.items():
        fpath = base_data_path / fname
        if fpath.exists():
            fields[qlib_name] = np.load(fpath, allow_pickle=True)

    # vwap: 成交额(千元)/成交量(手) -> amount*1000/(vol*100)，与 usim transformer 一致
    if (base_data_path / 'amount.npy').exists() and (base_data_path / 'vol.npy').exists():
        amount = np.load(base_data_path / 'amount.npy', allow_pickle=True).astype(np.float64)
        vol = np.load(base_data_path / 'vol.npy', allow_pickle=True).astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            vwap = np.where(vol > 0, amount * 1000 / (vol * 100), np.nan)
        fields['vwap'] = vwap.astype(np.float32)

    # change: 涨跌幅，qlib 用于涨跌停判断（limit_threshold）。pct_chg 为百分比，change = pct_chg/100
    if (base_data_path / 'pct_chg.npy').exists():
        pct_chg = np.load(base_data_path / 'pct_chg.npy', allow_pickle=True).astype(np.float64)
        fields['change'] = (pct_chg / 100).astype(np.float32)
    elif (base_data_path / 'close.npy').exists() and (base_data_path / 'close_prev.npy').exists():
        close = np.load(base_data_path / 'close.npy', allow_pickle=True).astype(np.float64)
        close_prev = np.load(base_data_path / 'close_prev.npy', allow_pickle=True).astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            chg = np.where(close_prev > 0, (close - close_prev) / close_prev, np.nan)
        fields['change'] = chg.astype(np.float32)

    return dates, tickers, fields


def convert_dates_format(dates):
    """20230101 -> 2023-01-01"""
    return [f"{int(d)//10000:04d}-{(int(d)%10000)//100:02d}-{int(d)%100:02d}" for d in dates]


def _filter_by_date_range(dates, fields, start_date=None, end_date=None):
    """按 start_date、end_date 过滤日期和数据（YYYYMMDD 格式）"""
    if start_date is None and end_date is None:
        return dates, fields

    dates = np.asarray(dates, dtype=np.int64)
    start_date = int(start_date) if start_date else dates.min()
    end_date = int(end_date) if end_date else dates.max()

    mask = (dates >= start_date) & (dates <= end_date)
    dates = dates[mask]
    fields = {k: v[mask, :] for k, v in fields.items()}
    return dates, fields


def convert_usim_to_qlib_direct(usim_path, qlib_dir, fields_include=None, start_date=None, end_date=None):
    """
    直接转换：usim .npy -> qlib .bin 格式
    不依赖 qlib 包。
    """
    dates, tickers, fields = load_usim_data(usim_path)
    if not fields:
        raise ValueError(f"No BaseData found in {usim_path}")

    dates, fields = _filter_by_date_range(dates, fields, start_date, end_date)
    if len(dates) == 0:
        # config 日期与 usim 数据无交集，回退到全量数据
        dates, tickers, fields = load_usim_data(usim_path)
        dates, fields = _filter_by_date_range(dates, fields, None, None)
        if len(dates) == 0:
            raise ValueError(f"No data in usim: {usim_path}")
        print(f"[usim->qlib] config 日期与数据无交集，使用全量: {dates.min()} ~ {dates.max()}")

    if fields_include:
        fields = {k: v for k, v in fields.items() if k in fields_include}

    qlib_dir = Path(qlib_dir)
    calendars_dir = qlib_dir / 'calendars'
    instruments_dir = qlib_dir / 'instruments'
    features_dir = qlib_dir / 'features'

    calendars_dir.mkdir(parents=True, exist_ok=True)
    instruments_dir.mkdir(parents=True, exist_ok=True)

    # 1. calendars/day.txt（qlib get_step_time 最后一步需要 calendar[i+1]，故需多一天作为边界）
    date_strs = convert_dates_format(dates)
    last_ts = pd.Timestamp(date_strs[-1])
    next_day = (last_ts + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    date_strs_with_end = list(date_strs) + [next_day]
    np.savetxt(calendars_dir / 'day.txt', date_strs_with_end, fmt='%s', encoding='utf-8')

    # 2. instruments/all.txt: symbol\tstart_datetime\tend_datetime
    start_dt = date_strs[0]
    end_dt = date_strs[-1]
    inst_lines = []

    for ticker in tickers:
        qlib_symbol = usim_ticker_to_qlib(ticker)
        if qlib_symbol:
            inst_lines.append(f"{qlib_symbol}\t{start_dt}\t{end_dt}")

    with open(instruments_dir / 'all.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(inst_lines))

    # 3. features/<symbol>/<field>.day.bin
    n_days, n_tickers = list(fields.values())[0].shape

    for ticker_idx, ticker in enumerate(tickers):
        qlib_symbol = usim_ticker_to_qlib(ticker)
        if not qlib_symbol:
            continue

        symbol_dir = features_dir / qlib_symbol.lower()
        symbol_dir.mkdir(parents=True, exist_ok=True)

        date_index = 0  # usim 全矩阵，起始索引为 0

        for field_name, data in fields.items():
            if data.shape != (n_days, n_tickers):
                continue
            series = data[:, ticker_idx].astype(np.float32)
            bin_data = np.hstack([np.float32(date_index), series]).astype('<f')
            bin_path = symbol_dir / f"{field_name}.day.bin"
            bin_data.tofile(str(bin_path))

    return len(dates), len(tickers), list(fields.keys())


def convert_usim_to_csv(usim_path, csv_dir, fields_include=None, start_date=None, end_date=None):
    """
    导出 usim 为 CSV（每股票一个文件），供 qlib dump_bin 使用。
    """
    dates, tickers, fields = load_usim_data(usim_path)
    if not fields:
        raise ValueError(f"No BaseData found in {usim_path}")

    dates, fields = _filter_by_date_range(dates, fields, start_date, end_date)
    if len(dates) == 0:
        raise ValueError(f"No data in date range start_date={start_date}, end_date={end_date}")

    if fields_include:
        fields = {k: v for k, v in fields.items() if k in fields_include}

    date_strs = convert_dates_format(dates)
    n_days, n_tickers = list(fields.values())[0].shape

    csv_dir = Path(csv_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)

    for ticker_idx, ticker in enumerate(tickers):
        qlib_symbol = usim_ticker_to_qlib(ticker)
        if not qlib_symbol:
            continue

        rows = []
        for day_idx in range(n_days):
            row = {'date': date_strs[day_idx], 'symbol': qlib_symbol}
            for fname, arr in fields.items():
                val = arr[day_idx, ticker_idx]
                row[fname] = val if not (np.isnan(val) or np.isinf(val)) else ''
            rows.append(row)

        df = pd.DataFrame(rows)
        out_path = csv_dir / f"{qlib_symbol}.csv"
        df.to_csv(out_path, index=False)

    return len(tickers)


def _qlib_to_tushare_code(qlib_symbol):
    """qlib 格式 -> Tushare 指数代码。SH000300 -> 000300.SH"""
    if not qlib_symbol or len(qlib_symbol) < 2:
        return None
    prefix = qlib_symbol[:2].upper()
    code = qlib_symbol[2:]
    if prefix == 'SH':
        return f'{code}.SH'
    if prefix == 'SZ':
        return f'{code}.SZ'
    return None


def add_benchmark_from_tushare(qlib_dir, benchmark_codes, start_date, end_date):
    """
    从 Tushare 获取指数日线，加入 qlib 数据，供 benchmark 使用。
    usim 的 ZZ500/HS300 是成分股权重，不是指数价格；qlib 需要指数 OHLCV。
    benchmark_codes: qlib 格式，如 ['SH000300', 'SH000905']
    token 从 .env 的 TUSHARE_TOKEN 读取。
    """
    try:
        import tushare as ts
    except ImportError:
        raise ImportError("tushare required for benchmark. Run: pip install tushare")

    from config.env_utils import require_tushare_token
    ts.set_token(require_tushare_token())
    pro = ts.pro_api()

    qlib_dir = Path(qlib_dir)
    calendars_path = qlib_dir / 'calendars' / 'day.txt'
    instruments_path = qlib_dir / 'instruments' / 'all.txt'
    features_dir = qlib_dir / 'features'

    if not calendars_path.exists():
        raise FileNotFoundError(f"Calendar not found: {calendars_path}. Run conversion first.")

    calendar_dates = [line.strip() for line in open(calendars_path, encoding='utf-8') if line.strip()]
    date_to_idx = {d: i for i, d in enumerate(calendar_dates)}
    start_dt, end_dt = calendar_dates[0], calendar_dates[-1]

    # 追加到 instruments
    new_inst_lines = []
    for qlib_sym in benchmark_codes:
        ts_code = _qlib_to_tushare_code(qlib_sym)
        if not ts_code:
            continue
        new_inst_lines.append(f"{qlib_sym}\t{start_dt}\t{end_dt}")

    with open(instruments_path, 'r', encoding='utf-8') as f:
        existing = f.read().strip()
    with open(instruments_path, 'w', encoding='utf-8') as f:
        if existing:
            f.write(existing + '\n')
        f.write('\n'.join(new_inst_lines))

    # 获取指数日线并写入 features
    start_str = f"{start_dt.replace('-', '')}" if start_date is None else str(start_date)
    end_str = f"{end_dt.replace('-', '')}" if end_date is None else str(end_date)

    for qlib_sym in benchmark_codes:
        ts_code = _qlib_to_tushare_code(qlib_sym)
        if not ts_code:
            continue
        try:
            df = pro.index_daily(ts_code=ts_code, start_date=start_str, end_date=end_str)
        except Exception:
            df = pro.pro_bar(ts_code=ts_code, asset='I', start_date=start_str, end_date=end_str)
        if df is None or df.empty:
            continue
        df = df.sort_values('trade_date')
        df['date'] = df['trade_date'].apply(lambda x: f"{str(x)[:4]}-{str(x)[4:6]}-{str(x)[6:8]}")
        df = df.set_index('date')

        symbol_dir = features_dir / qlib_sym.lower()
        symbol_dir.mkdir(parents=True, exist_ok=True)

        vol_col = 'vol' if 'vol' in df.columns else 'amount'
        for field, col in [('open', 'open'), ('high', 'high'), ('low', 'low'), ('close', 'close'),
                           ('volume', vol_col)]:
            if col not in df.columns:
                continue
            series = df[col].reindex(calendar_dates).ffill().bfill().fillna(0).astype(np.float32)
            date_index = 0
            bin_data = np.hstack([np.float32(date_index), series.values]).astype('<f')
            bin_path = symbol_dir / f"{field}.day.bin"
            bin_data.tofile(str(bin_path))

        # factor: 指数无复权，全为 1
        n = len(calendar_dates)
        factor_data = np.hstack([np.float32(0), np.ones(n, dtype=np.float32)]).astype('<f')
        factor_data.tofile(str(symbol_dir / 'factor.day.bin'))


def run_qlib_dump_bin(csv_path, qlib_dir, freq='day', include_fields=None):
    """
    调用 qlib dump_bin 将 CSV 转为 .bin（需安装 qlib）
    """
    try:
        from qlib.scripts.dump_bin import DumpDataAll
    except ImportError as e:
        raise ImportError(
            "qlib not installed or dump_bin not found. Run: pip install pyqlib\n"
            "Or use use_dump_bin: false for direct conversion (no qlib required)."
        ) from e

    include_str = ','.join(include_fields) if include_fields else 'open,high,low,close,volume,factor'
    dumper = DumpDataAll(
        data_path=str(csv_path),
        qlib_dir=str(qlib_dir),
        freq=freq,
        date_field_name='date',
        symbol_field_name='symbol',
        exclude_fields='',
        include_fields=include_str,
    )
    dumper.dump()


def resolve_paths(config, project_root):
    """解析路径，支持 base_dir + date"""
    base_dir = Path(config.get('base_dir', project_root / 'run_dir' / 'offline'))
    if not base_dir.is_absolute():
        base_dir = project_root / base_dir

    date_str = config.get('date')
    if date_str:
        date_str = str(date_str)
        date_dir = base_dir / date_str
        if 'usim_path' not in config or config['usim_path'] is None:
            config['usim_path'] = str(date_dir / 'usim')
        if 'output_dir' not in config or config['output_dir'] is None:
            config['output_dir'] = str(date_dir / 'holds')

    for key in ['usim_path', 'output_dir', 'csv_dir']:
        if key in config and config[key]:
            p = Path(config[key])
            if not p.is_absolute():
                config[key] = str(project_root / config[key])


def main():
    """独立运行入口，使用 backtest.yaml 配置"""
    parser = argparse.ArgumentParser(description='Convert USIM data to Qlib format')
    parser.add_argument('--config', type=str, required=True, help='YAML config (e.g. yamls/backtest/backtest.yaml)')
    parser.add_argument('--use-dump-bin', action='store_true', help='Use qlib dump_bin')
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}

    resolve_paths(config, project_root)
    usim_path = config.get('usim_path')
    output_dir = config.get('output_dir', '')
    if not usim_path:
        raise ValueError("'usim_path' required. Set via base_dir + date.")
    if not output_dir:
        output_dir = str(Path(usim_path).parent.parent / 'holds')

    qlib_dir = Path(output_dir) / 'qlib'
    config['use_dump_bin'] = config.get('use_dump_bin', args.use_dump_bin)

    print(f'USIM path: {usim_path}')
    print(f'Qlib output: {qlib_dir}')
    if config.get('start_date') or config.get('end_date'):
        print(f'Date range: {config.get("start_date") or "min"} ~ {config.get("end_date") or "max"}')

    if config.get('use_dump_bin'):
        csv_dir = Path(output_dir) / 'qlib_csv'
        csv_dir.mkdir(parents=True, exist_ok=True)
        n = convert_usim_to_csv(usim_path, csv_dir, fields_include=config.get('fields'),
                                start_date=config.get('start_date'), end_date=config.get('end_date'))
        print(f'Exported {n} stocks to CSV')
        run_qlib_dump_bin(csv_dir, qlib_dir, include_fields=config.get('fields'))
    else:
        n_days, n_tickers, field_names = convert_usim_to_qlib_direct(
            usim_path, qlib_dir, fields_include=config.get('fields'),
            start_date=config.get('start_date'), end_date=config.get('end_date')
        )
        print(f'Converted: {n_days} days, {n_tickers} tickers, fields: {field_names}')

    if config.get('add_benchmark', True) and config.get('benchmark'):
        benchmark = config.get('benchmark')
        codes = [benchmark] if isinstance(benchmark, str) else benchmark
        try:
            add_benchmark_from_tushare(
                qlib_dir, codes,
                start_date=config.get('start_date'), end_date=config.get('end_date')
            )
            print(f'Added benchmark from Tushare: {codes}')
        except Exception as e:
            print(f'Warning: failed to add benchmark {codes}: {e}')
    print('Done.')


if __name__ == '__main__':
    main()
