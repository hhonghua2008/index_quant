import os, sys
import numpy as np
import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
import copy, time
import dataclasses
from dataclasses import dataclass, field, asdict
import argparse
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # project root
sys.path.insert(0, parent_dir)

from config.log_utils import get_logger
from config.env_utils import require_tushare_token

# 从 .env 加载 token，避免硬编码
ts.set_token(require_tushare_token())

# Lazy-loaded pro API object to avoid initialization during import
_pro_api = None

def _get_pro():
    """Lazy initialization of tushare pro API to avoid initialization during import.
    This prevents errors when the module is imported in multiprocessing spawn mode.
    """
    global _pro_api
    if _pro_api is None:
        try:
            _pro_api = ts.pro_api()
        except Exception as e:
            import pandas as pd
            if isinstance(e, pd.errors.EmptyDataError):
                ts.set_token(require_tushare_token())
                _pro_api = ts.pro_api()
            else:
                raise
    return _pro_api

class Downloader:
    @dataclasses.dataclass
    class Config:
        raw_data_path: str
        start_date: int
        end_date: int
        index: dict = field(default_factory=dict)
        download_market: bool = True
        download_daily_basic: bool = True
        download_finance: bool = True
        download_industry: bool = True
        download_index: bool = True
        download_st_info: bool = True
        # 指数 ETF 专用：与 download_market 二选一为宜（建议单独 raw_data_path）
        download_etf_market: bool = False
        etf_ts_codes: list = field(default_factory=list)
        # 指数官方日线（index_daily）：写入 market/ 目录，与 ETF/股票 daily 文件格式一致，供 USIM 窄宇宙「只跟指数」
        download_index_market: bool = False
        index_ts_codes: list = field(default_factory=list)
        # 指数日度估值（index_dailybasic）：写入 daily_basic/ 目录，供 USIM merge 到 market
        download_index_daily_basic: bool = False


    def __init__(self, **config):
        logger = config.pop('logger', None)
        self.init_logger(logger)
        filtered_config = self.filter_params(self.Config, config)
        self.config = self.Config(**filtered_config)


    def init_logger(self, logger):
        if logger == None:
            class_name = type(self).__name__
            self.logger = get_logger(f'./{class_name}.log')
        else:
            self.logger = logger


    def filter_params(self, data_class, data):
        fields = data_class.__dataclass_fields__.keys()
        return {k:v for k, v in data.items() if k in fields}



    def download_trade_days(self):
        # 获取交易日信息
        df = _get_pro().trade_cal(exchange='', start_date=self.config.start_date, end_date=self.config.end_date)
        # 过滤出开市的日子
        if df.empty:
            self.logger.warning('No trading days data retrieved')
            open_days = []
        else:
            open_days = df[df.is_open==1]['cal_date'].tolist()
        file_path = os.path.join(self.config.raw_data_path, 'tradedays.txt')
        if os.path.exists(file_path):
            with open(file_path, 'r') as file:
                while True:
                    line =  file.readline()
                    if line != '':
                        line = line.strip('\n').strip()
                        if line:  # 确保不是空字符串
                            open_days.append(line)
                    else:
                        break
                    
        self.open_days = sorted(list(set(open_days)))
        with open(file_path, 'w') as file:
            for day in self.open_days:
                file.write(day + '\n')
        self.logger.info(f'finished download_trade_days.')
        return


    def download_market_data(self, incremental=True):
        """
        下载市场数据
        
        Args:
            incremental: 是否启用增量下载模式，默认True
        """
        # 确保open_days已初始化
        if not hasattr(self, 'open_days'):
            self.download_trade_days()
        
        dir_path = os.path.join(self.config.raw_data_path, 'market')
        start_date = datetime.strptime(str(self.config.start_date), "%Y%m%d")
        end_date = datetime.strptime(str(self.config.end_date), "%Y%m%d")

        current_date = start_date
        self.logger.info(f'start download stock data from {current_date} (incremental={incremental})')
        num = 0
        skipped = 0
        downloaded = 0
        
        while current_date <= end_date:
            year = current_date.strftime('%Y')
            month = current_date.strftime('%m')
            day = current_date.strftime('%d')
            date_str = f"{year}-{month}-{day}"
            file_path = os.path.join(dir_path, str(year), str(month), str(day), f"{date_str}.txt")

            # 获取数据
            date_str = f"{year}{month}{day}"
            if date_str in self.open_days:
                # 增量下载：检查文件是否已存在
                if incremental and os.path.exists(file_path):
                    skipped += 1
                else:
                    # 下载daily数据
                    df = _get_pro().daily(trade_date=date_str)
                    
                    if df.empty:
                        self.logger.info(f'daily {date_str} is empty')
                    else:
                        # 下载adj_factor数据
                        adj_factor = _get_pro().adj_factor(ts_code='', trade_date=date_str)
                        df = pd.merge(df, adj_factor, how = 'left', on = ['ts_code', 'trade_date'])
                        
                        # 保存daily数据（包含adj_factor）
                        os.makedirs(os.path.dirname(file_path), exist_ok=True)
                        df.to_csv(file_path, sep='\t', index=False)
                        downloaded += 1
                    time.sleep(0.002)
            current_date += timedelta(days=1)
            num += 1
            if num % 100 == 0:
                self.logger.info(f'processed {num} days, downloaded: {downloaded}, skipped: {skipped}, current day: {current_date}')
        
        self.logger.info(f'finished download_market_data: downloaded {downloaded} files, skipped {skipped} files')
        return

    def _fetch_etf_fund_daily(self, ts_code, start_s, end_s):
        """
        场内 ETF 行情须用 fund_daily；pro.daily 仅股票，对 510300.SH 等会返回空。
        单次最多约 5000 行，过长区间按年切片请求。
        """
        pro = _get_pro()
        if not hasattr(pro, 'fund_daily'):
            self.logger.error('当前 tushare 无 fund_daily，请升级 tushare.pro')
            return None
        start_dt = datetime.strptime(start_s, '%Y%m%d')
        end_dt = datetime.strptime(end_s, '%Y%m%d')
        chunks = []
        cursor = start_dt
        while cursor <= end_dt:
            chunk_end = datetime(cursor.year, 12, 31)
            if chunk_end > end_dt:
                chunk_end = end_dt
            a = cursor.strftime('%Y%m%d')
            b = chunk_end.strftime('%Y%m%d')
            try:
                part = pro.fund_daily(ts_code=ts_code, start_date=a, end_date=b)
            except Exception as e:
                self.logger.warning(f'fund_daily failed {ts_code} {a}-{b}: {e}')
                part = None
            if part is not None and not part.empty:
                chunks.append(part)
            cursor = chunk_end + timedelta(days=1)
            time.sleep(0.05)
        if not chunks:
            return None
        return pd.concat(chunks, ignore_index=True)

    def _fetch_index_daily(self, ts_code, start_s, end_s):
        """
        指数官方日线：Tushare index_daily；过长区间按年切片。
        """
        pro = _get_pro()
        if not hasattr(pro, "index_daily"):
            self.logger.error("当前 tushare 无 index_daily，请升级 tushare.pro")
            return None
        start_dt = datetime.strptime(start_s, "%Y%m%d")
        end_dt = datetime.strptime(end_s, "%Y%m%d")
        chunks = []
        cursor = start_dt
        while cursor <= end_dt:
            chunk_end = datetime(cursor.year, 12, 31)
            if chunk_end > end_dt:
                chunk_end = end_dt
            a = cursor.strftime("%Y%m%d")
            b = chunk_end.strftime("%Y%m%d")
            try:
                part = pro.index_daily(ts_code=ts_code, start_date=a, end_date=b)
            except Exception as e:
                self.logger.warning(f"index_daily failed {ts_code} {a}-{b}: {e}")
                part = None
            if part is not None and not part.empty:
                chunks.append(part)
            cursor = chunk_end + timedelta(days=1)
            time.sleep(0.05)
        if not chunks:
            return None
        return pd.concat(chunks, ignore_index=True)

    def download_etf_market_data(self, incremental=True):
        """
        按交易日写入 market/YYYY/MM/DD/*.txt，仅含配置的 ETF 行（与全市场 daily 文件格式一致，供 USIM 使用）。
        使用 Tushare fund_daily（场内基金日线）；复权尝试 fund_adj，否则 adj_factor=1。
        """
        if not hasattr(self, 'open_days'):
            self.download_trade_days()
        codes = list(getattr(self.config, 'etf_ts_codes', None) or [])
        if not codes:
            self.logger.warning('download_etf_market_data: etf_ts_codes 为空，跳过')
            return
        dir_path = os.path.join(self.config.raw_data_path, 'market')
        start_s = str(self.config.start_date)
        end_s = str(self.config.end_date)
        self.logger.info(
            f'download_etf_market_data: {len(codes)} 只 ETF, {start_s}-{end_s}, incremental={incremental}'
        )
        all_parts = []
        pro = _get_pro()
        for ts_code in codes:
            df = self._fetch_etf_fund_daily(ts_code, start_s, end_s)
            if df is None or df.empty:
                self.logger.warning(f'fund_daily empty {ts_code}（需积分权限 fund_daily；股票 daily 不含 ETF）')
                continue
            if 'trade_date' in df.columns:
                df = df.copy()
                df['trade_date'] = df['trade_date'].astype(str).str.replace('-', '', regex=False)
            # 与股票 daily 对齐：USIM 需要 pre_close、adj_factor
            if 'pre_close' not in df.columns and 'close' in df.columns:
                df = df.sort_values('trade_date').reset_index(drop=True)
                df['pre_close'] = df['close'].shift(1)
            try:
                if hasattr(pro, 'fund_adj'):
                    adj = pro.fund_adj(ts_code=ts_code, start_date=start_s, end_date=end_s)
                    if adj is not None and not adj.empty and 'trade_date' in adj.columns:
                        adj = adj.copy()
                        adj['trade_date'] = adj['trade_date'].astype(str).str.replace('-', '', regex=False)
                        if 'adj_factor' in adj.columns:
                            df = pd.merge(
                                df,
                                adj[['ts_code', 'trade_date', 'adj_factor']],
                                how='left',
                                on=['ts_code', 'trade_date'],
                            )
            except Exception as e:
                self.logger.warning(f'ETF 复权合并跳过 {ts_code}: {e}')
            if 'adj_factor' not in df.columns:
                df['adj_factor'] = 1.0
            all_parts.append(df)
            time.sleep(0.05)
        if not all_parts:
            self.logger.error('download_etf_market_data: 无有效数据')
            return
        mega = pd.concat(all_parts, ignore_index=True)
        if 'trade_date' not in mega.columns:
            self.logger.error('download_etf_market_data: 缺少 trade_date 列')
            return
        mega['trade_date'] = mega['trade_date'].astype(str).str.replace('-', '', regex=False)
        written = 0
        for trade_date, group in mega.groupby('trade_date'):
            date_str = str(trade_date).strip()
            if len(date_str) != 8 or not date_str.isdigit():
                continue
            if date_str not in self.open_days:
                continue
            year, month, day = date_str[:4], date_str[4:6], date_str[6:8]
            file_path = os.path.join(dir_path, year, month, day, f'{year}-{month}-{day}.txt')
            if incremental and os.path.exists(file_path):
                try:
                    old = pd.read_csv(file_path, sep='\t')
                    merged = pd.concat([old, group], ignore_index=True)
                    merged = merged.drop_duplicates(subset=['ts_code'], keep='last')
                    group = merged
                except Exception as e:
                    self.logger.warning(f'merge existing {file_path}: {e}')
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            group.to_csv(file_path, sep='\t', index=False)
            written += 1
        self.logger.info(f'download_etf_market_data: 写入 {written} 个交易日文件 (groupby 共 {mega["trade_date"].nunique()} 天)')
        return

    def download_index_market_data(self, incremental=True):
        """
        按交易日写入 market/YYYY/MM/DD/*.txt，仅含配置的指数 ts_code（与股票/ETF daily 文件格式一致）。
        使用 Tushare index_daily；无复权，adj_factor=1。列不齐时补 pre_close / pct_chg / change。
        """
        if not hasattr(self, "open_days"):
            self.download_trade_days()
        codes = list(getattr(self.config, "index_ts_codes", None) or [])
        if not codes:
            self.logger.warning("download_index_market_data: index_ts_codes 为空，跳过")
            return
        dir_path = os.path.join(self.config.raw_data_path, "market")
        start_s = str(self.config.start_date)
        end_s = str(self.config.end_date)
        self.logger.info(
            f"download_index_market_data: {len(codes)} 条指数, {start_s}-{end_s}, incremental={incremental}"
        )
        all_parts = []
        for ts_code in codes:
            df = self._fetch_index_daily(ts_code, start_s, end_s)
            if df is None or df.empty:
                self.logger.warning(f"index_daily empty {ts_code}")
                continue
            df = df.copy()
            if "trade_date" in df.columns:
                df["trade_date"] = df["trade_date"].astype(str).str.replace("-", "", regex=False)
            if "ts_code" not in df.columns:
                df["ts_code"] = ts_code
            df = df.sort_values("trade_date").reset_index(drop=True)
            if "pre_close" not in df.columns and "close" in df.columns:
                df["pre_close"] = df["close"].shift(1)
            if "pct_chg" not in df.columns and "close" in df.columns and "pre_close" in df.columns:
                with np.errstate(divide="ignore", invalid="ignore"):
                    pc = np.where(
                        df["pre_close"].astype(float) > 0,
                        (df["close"].astype(float) - df["pre_close"].astype(float))
                        / df["pre_close"].astype(float)
                        * 100.0,
                        np.nan,
                    )
                df["pct_chg"] = pc
            if "change" not in df.columns and "close" in df.columns and "pre_close" in df.columns:
                df["change"] = df["close"].astype(float) - df["pre_close"].astype(float)
            for col in ("vol", "amount"):
                if col not in df.columns:
                    df[col] = 0.0
            df["adj_factor"] = 1.0
            all_parts.append(df)
            time.sleep(0.05)
        if not all_parts:
            self.logger.error("download_index_market_data: 无有效数据")
            return
        mega = pd.concat(all_parts, ignore_index=True)
        if "trade_date" not in mega.columns:
            self.logger.error("download_index_market_data: 缺少 trade_date 列")
            return
        mega["trade_date"] = mega["trade_date"].astype(str).str.replace("-", "", regex=False)
        written = 0
        for trade_date, group in mega.groupby("trade_date"):
            date_str = str(trade_date).strip()
            if len(date_str) != 8 or not date_str.isdigit():
                continue
            if date_str not in self.open_days:
                continue
            year, month, day = date_str[:4], date_str[4:6], date_str[6:8]
            file_path = os.path.join(dir_path, year, month, day, f"{year}-{month}-{day}.txt")
            if incremental and os.path.exists(file_path):
                try:
                    old = pd.read_csv(file_path, sep="\t")
                    merged = pd.concat([old, group], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["ts_code"], keep="last")
                    group = merged
                except Exception as e:
                    self.logger.warning(f"merge existing {file_path}: {e}")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            group.to_csv(file_path, sep="\t", index=False)
            written += 1
        self.logger.info(
            f"download_index_market_data: 写入 {written} 个交易日文件 (groupby 共 {mega['trade_date'].nunique()} 天)"
        )
        return

    def download_stock_industry(self):
        df = _get_pro().index_classify(level='L1', src='SW2021')
        l1_codes = df['index_code'].tolist()

        df = pd.DataFrame()
        for l1_code in l1_codes:
            data = _get_pro().index_member_all(l1_code=l1_code)
            df = pd.concat([df, data])
        
        filename = os.path.join(self.config.raw_data_path, 'industry.csv')
        df.to_csv(filename)
        self.logger.info(f'finished download_stock_industry, shape = {df.shape}.')
        return
    

    def download_industry_idx(self, level = 'L1'):
        # 获取一级分类
        df = _get_pro().index_classify(level=level, src='SW2021')

        # 检查数据
        if df.empty:
            print("没有获取到数据")
            return None

        # 对一级分类进行idx化
        df['idx'] = pd.factorize(df['index_code'])[0]  # 使用pd.factorize进行索引化
        filename = os.path.join(self.config.raw_data_path, f'{level}_industry_idx.csv')
        df.to_csv(filename)
        self.logger.info(f'finished get_industry_idx for {level}, saved to {filename}')
        return

 
    def download_industry_data(self):
        self.download_stock_industry()
        self.download_industry_idx(level = 'L1')
        self.download_industry_idx(level = 'L2')
        return


    def download_index_data(self, incremental=True):
        """
        下载指数数据
        
        Args:
            incremental: 是否启用增量下载模式，默认True
        """
        dir_path = os.path.join(self.config.raw_data_path, 'index')
        start_date = datetime.strptime(str(self.config.start_date), "%Y%m%d")
        end_date = datetime.strptime(str(self.config.end_date), "%Y%m%d")

        current_date = start_date
        self.logger.info(f'start download index data from {current_date} (incremental={incremental})')
        num = 0
        last_month = None
        skipped = 0
        downloaded = 0
        
        while current_date <= end_date:
            year = current_date.strftime('%Y')
            month = current_date.strftime('%m')
            date_str = f"{year}-{month}"
            
            if month != last_month:
                start_date_str = f"{year}{month}01"
                end_date_str = f"{year}{month}31"
                
                for name, index_code in self.config.index.items():
                    file_path = os.path.join(dir_path, str(year), str(month), f"{name}-{date_str}.txt")
                    
                    # 增量下载：检查文件是否已存在
                    if incremental and os.path.exists(file_path):
                        skipped += 1
                        self.logger.info(f'skipped index data {name} {date_str} (already exists)')
                    else:
                        df = _get_pro().index_weight(index_code = index_code, start_date = start_date_str, end_date = end_date_str)
                        
                        if df.empty:
                            self.logger.info(f'index {name} {date_str} is empty')
                        else:
                            trade_date = df['trade_date'].values[0]
                            os.makedirs(os.path.dirname(file_path), exist_ok=True)
                            df.to_csv(file_path, sep='\t', index=False)
                            downloaded += 1
                            self.logger.info(f'downloaded index data {name} {date_str}.')
                        time.sleep(0.4)
                last_month = month
            current_date += timedelta(days=1)
            num += 1
        
        self.logger.info(f'finished download_index_data: downloaded {downloaded} files, skipped {skipped} files')
        return


    def download_st_info(self):
        start_date = datetime.strptime(str(self.config.start_date), '%Y%m%d')
        end_date = datetime.strptime(str(self.config.end_date), '%Y%m%d')
        name_changes = _get_pro().namechange(start_date = start_date.strftime('%Y%m%d'), end_date=end_date.strftime('%Y%m%d'))
        st_changes = name_changes[name_changes['name'].str.contains('ST', na=False)]
            
        # 保存为CSV文件
        filename = os.path.join(self.config.raw_data_path, 'st_info.csv')
        st_changes.to_csv(filename, index=False)
        print(f"saved st_info to {filename}")
        return

    
    def download_batch_financial_data(self, start_date, end_date):
        start_year = start_date.strftime('%Y')
        start_month = start_date.strftime('%m')

        end_year = end_date.strftime('%Y')
        end_month = end_date.strftime('%m')

        current_date = start_date
        self.logger.info(f'start download stock financial data from {current_date}')
        num = 0
        df = pd.DataFrame()
        last_date = str(self.config.start_date)
        while current_date <= end_date:
            year = current_date.strftime('%Y')
            month = current_date.strftime('%m')
            day = current_date.strftime('%d')
            month_day = f'{month}{day}'
            if month_day in ['0331', '0630', '0930', '1231']:
                date_str = f"{year}{month}{day}"
                data  = _get_pro().fina_indicator_vip(start_date = last_date, end_date = date_str)
                self.logger.info(f'start download stock financial data {last_date}-{date_str}')
                df = pd.concat([df, data])
                last_date = date_str
            current_date += timedelta(days=1)
        return df


    def download_daily_basic_data(self, incremental=True):
        """
        下载daily_basic数据（包含pe, pb, ps, turnover_rate等字段）
        
        Args:
            incremental: 是否启用增量下载模式，默认True
        
        注意：tushare daily_basic接口限制每分钟200次，因此每次请求间隔至少0.3秒
        """
        # 确保open_days已初始化
        if not hasattr(self, 'open_days'):
            self.download_trade_days()
        
        dir_path = os.path.join(self.config.raw_data_path, 'daily_basic')
        start_date = datetime.strptime(str(self.config.start_date), "%Y%m%d")
        end_date = datetime.strptime(str(self.config.end_date), "%Y%m%d")

        current_date = start_date
        self.logger.info(f'start download daily_basic data from {current_date} (incremental={incremental})')
        num = 0
        skipped = 0
        downloaded = 0
        failed = 0
        
        # tushare限制每分钟200次，每次请求间隔至少0.3秒，使用0.35秒更安全
        request_interval = 0.35
        # 频率限制检测：每分钟最多200次
        max_requests_per_minute = 200
        request_times = []  # 记录最近一分钟的请求时间
        
        while current_date <= end_date:
            year = current_date.strftime('%Y')
            month = current_date.strftime('%m')
            day = current_date.strftime('%d')
            date_str = f"{year}-{month}-{day}"
            file_path = os.path.join(dir_path, str(year), str(month), str(day), f"{date_str}.txt")

            # 获取数据
            date_str = f"{year}{month}{day}"
            if date_str in self.open_days:
                # 增量下载：检查文件是否已存在
                if incremental and os.path.exists(file_path):
                    skipped += 1
                else:
                    # 频率限制检测：如果最近一分钟请求次数过多，等待
                    current_time = time.time()
                    # 清理一分钟前的请求记录
                    request_times = [t for t in request_times if current_time - t < 60]
                    
                    if len(request_times) >= max_requests_per_minute:
                        # 等待到下一分钟
                        wait_time = 60 - (current_time - request_times[0]) + 1
                        self.logger.info(f'Rate limit reached, waiting {wait_time:.1f} seconds...')
                        time.sleep(wait_time)
                        request_times = []  # 重置请求记录
                    
                    # 重试机制
                    max_retries = 3
                    retry_count = 0
                    success = False
                    
                    while retry_count < max_retries and not success:
                        try:
                            request_times.append(time.time())
                            daily_basic = _get_pro().daily_basic(trade_date=date_str)
                            
                            if daily_basic.empty:
                                self.logger.debug(f'daily_basic {date_str} is empty')
                                success = True  # 空数据也算成功
                            else:
                                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                                daily_basic.to_csv(file_path, sep='\t', index=False)
                                downloaded += 1
                                success = True
                        except Exception as e:
                            error_msg = str(e)
                            # 检测是否是频率限制错误
                            if '每分钟最多访问' in error_msg or '200次' in error_msg:
                                retry_count += 1
                                if retry_count < max_retries:
                                    # 频率限制，等待更长时间
                                    wait_time = 60 + retry_count * 10  # 等待60秒+额外时间
                                    self.logger.warning(f'Rate limit hit for {date_str}, waiting {wait_time} seconds before retry {retry_count}/{max_retries}...')
                                    time.sleep(wait_time)
                                    request_times = []  # 重置请求记录
                                else:
                                    self.logger.error(f'Failed to fetch daily_basic for {date_str} after {max_retries} retries: {error_msg}')
                                    failed += 1
                            else:
                                # 其他错误，记录但不重试
                                self.logger.warning(f'Failed to fetch daily_basic for {date_str}: {error_msg}')
                                failed += 1
                                success = True  # 标记为"处理完成"，避免无限重试
                        
                        # 请求间隔
                        if not success or retry_count < max_retries:
                            time.sleep(request_interval)
                    else:
                        # 如果成功，也需要等待请求间隔
                        time.sleep(request_interval)
            current_date += timedelta(days=1)
            num += 1
            if num % 100 == 0:
                self.logger.info(f'processed {num} days, downloaded: {downloaded}, skipped: {skipped}, failed: {failed}, current day: {current_date}')
        
        self.logger.info(f'finished download_daily_basic_data: downloaded {downloaded} files, skipped {skipped} files, failed {failed} files')
        return

    def download_index_daily_basic_data(self, incremental=True):
        """
        下载 index_dailybasic 数据，按交易日写入 raw_data/daily_basic/YYYY/MM/DD/*.txt。
        用于与 index_daily 合并，扩展指数窄宇宙可用字段（估值/换手等）。
        """
        if not hasattr(self, 'open_days'):
            self.download_trade_days()

        pro = _get_pro()
        api = getattr(pro, 'index_dailybasic', None)
        if api is None:
            self.logger.error('当前 tushare 无 index_dailybasic 接口，请确认版本/权限')
            return

        codes = set(getattr(self.config, 'index_ts_codes', None) or [])
        dir_path = os.path.join(self.config.raw_data_path, 'daily_basic')
        start_date = datetime.strptime(str(self.config.start_date), "%Y%m%d")
        end_date = datetime.strptime(str(self.config.end_date), "%Y%m%d")
        current_date = start_date
        self.logger.info(
            f'start download index_dailybasic data from {current_date} '
            f'(incremental={incremental}, index_cnt={len(codes)})'
        )
        num = 0
        skipped = 0
        downloaded = 0
        failed = 0
        request_interval = 0.35
        max_requests_per_minute = 200
        request_times = []

        while current_date <= end_date:
            year = current_date.strftime('%Y')
            month = current_date.strftime('%m')
            day = current_date.strftime('%d')
            file_path = os.path.join(dir_path, str(year), str(month), str(day), f"{year}-{month}-{day}.txt")
            date_str = f"{year}{month}{day}"

            if date_str in self.open_days:
                if incremental and os.path.exists(file_path):
                    skipped += 1
                else:
                    current_time = time.time()
                    request_times = [t for t in request_times if current_time - t < 60]
                    if len(request_times) >= max_requests_per_minute:
                        wait_time = 60 - (current_time - request_times[0]) + 1
                        self.logger.info(f'Rate limit reached, waiting {wait_time:.1f} seconds...')
                        time.sleep(wait_time)
                        request_times = []

                    max_retries = 3
                    retry_count = 0
                    success = False
                    while retry_count < max_retries and not success:
                        try:
                            request_times.append(time.time())
                            df = api(trade_date=date_str)
                            if df is None or df.empty:
                                self.logger.debug(f'index_dailybasic {date_str} is empty')
                                success = True
                            else:
                                if codes and 'ts_code' in df.columns:
                                    df = df[df['ts_code'].isin(codes)]
                                if df.empty:
                                    success = True
                                else:
                                    os.makedirs(os.path.dirname(file_path), exist_ok=True)
                                    df.to_csv(file_path, sep='\t', index=False)
                                    downloaded += 1
                                    success = True
                        except Exception as e:
                            error_msg = str(e)
                            retry_count += 1
                            if retry_count < max_retries:
                                wait_time = 30 + retry_count * 10
                                self.logger.warning(
                                    f'Failed index_dailybasic {date_str}, retry {retry_count}/{max_retries}, '
                                    f'wait {wait_time}s: {error_msg}'
                                )
                                time.sleep(wait_time)
                                request_times = []
                            else:
                                self.logger.error(
                                    f'Failed to fetch index_dailybasic for {date_str} after {max_retries} retries: {error_msg}'
                                )
                                failed += 1
                                success = True
                        if not success:
                            time.sleep(request_interval)
                    time.sleep(request_interval)

            current_date += timedelta(days=1)
            num += 1
            if num % 100 == 0:
                self.logger.info(
                    f'processed {num} days, downloaded: {downloaded}, skipped: {skipped}, '
                    f'failed: {failed}, current day: {current_date}'
                )

        self.logger.info(
            f'finished download_index_daily_basic_data: downloaded {downloaded} files, '
            f'skipped {skipped} files, failed {failed} files'
        )
        return

    def download_financial_data(self, incremental=True):
        """
        下载财务数据，使用 pro.fina_indicator_vip 接口
        每次调用可一次性下载全部上市公司的财务数据，无需按股票逐个请求
        
        Args:
            incremental: 是否启用增量下载模式，默认True
        """
        dir_path = os.path.join(self.config.raw_data_path, 'finance')
        start_date_str = str(self.config.start_date)
        end_date_str = str(self.config.end_date)
        
        meta_file = os.path.join(dir_path, 'finance_meta.json')
        existing_file = os.path.join(dir_path, 'finance_all.csv')
        
        # 增量模式：检查是否已有完整数据覆盖配置的日期范围
        if incremental and os.path.exists(meta_file) and os.path.exists(existing_file):
            try:
                import json
                with open(meta_file, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                meta_start = meta.get('start_date', '')
                meta_end = meta.get('end_date', '')
                if meta_start <= start_date_str and meta_end >= end_date_str:
                    self.logger.info(f'Skipping finance download: existing data covers {meta_start}-{meta_end} (requested {start_date_str}-{end_date_str})')
                    return
            except Exception as e:
                self.logger.warning(f'Failed to load finance meta: {e}')
        
        # 加载已有数据（用于合并）
        existing_data = None
        if incremental and os.path.exists(existing_file):
            try:
                existing_data = pd.read_csv(existing_file, sep='\t')
                self.logger.info(f'Loaded existing finance data: {len(existing_data)} rows for merge')
            except Exception as e:
                self.logger.warning(f'Failed to load existing finance data: {e}')
                existing_data = None
        
        # 使用 fina_indicator_vip 一次性下载全部上市公司财务数据
        self.logger.info(f'Downloading finance data via fina_indicator_vip: {start_date_str} to {end_date_str}')
        all_data = []
        
        max_retries = 3
        for retry in range(max_retries):
            try:
                df = _get_pro().fina_indicator_vip(start_date=start_date_str, end_date=end_date_str)
                if df is not None and not df.empty:
                    all_data.append(df)
                    self.logger.info(f'Downloaded {len(df)} rows from fina_indicator_vip')
                    break
                else:
                    self.logger.warning('fina_indicator_vip returned empty data')
                    break
            except Exception as e:
                error_msg = str(e)
                self.logger.warning(f'fina_indicator_vip failed (retry {retry + 1}/{max_retries}): {error_msg}')
                if retry < max_retries - 1:
                    wait_time = 60 + retry * 10
                    self.logger.info(f'Waiting {wait_time}s before retry...')
                    time.sleep(wait_time)
                else:
                    self.logger.error(f'Failed to download finance data after {max_retries} retries')
                    return
        
        if not all_data:
            self.logger.warning('No finance data downloaded')
            return
        
        # 合并新数据与已有数据
        combined_df = pd.concat(all_data, ignore_index=True)
        if existing_data is not None and not existing_data.empty:
            combined_df = pd.concat([existing_data, combined_df], ignore_index=True)
        
        # 去重：按 ann_date, ts_code, end_date 去重，保留最新
        sort_columns = ['end_date', 'ts_code', 'ann_date']
        if 'update_flag' in combined_df.columns:
            sort_columns.append('update_flag')
        combined_df = combined_df.sort_values(by=sort_columns)
        combined_df = combined_df.drop_duplicates(subset=['ann_date', 'ts_code', 'end_date'], keep='last')
        combined_df = combined_df.drop_duplicates(subset=['ts_code', 'end_date'], keep='first')
        
        # 保存
        os.makedirs(dir_path, exist_ok=True)
        output_file = os.path.join(dir_path, 'finance_all.csv')
        combined_df.to_csv(output_file, sep='\t', index=False)
        
        # 保存 meta（记录已下载的日期范围）
        try:
            import json
            meta = {'start_date': start_date_str, 'end_date': end_date_str}
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.warning(f'Failed to save finance meta: {e}')
        
        self.logger.info(f'Finished download_financial_data: total {len(combined_df)} rows, saved to {output_file}')
        return


    def process(self, incremental=True):
        """
        执行下载流程，根据 config 中的 download_* 标志决定下载哪些类型
        """
        if not os.path.exists(self.config.raw_data_path):
            os.makedirs(self.config.raw_data_path)
        self.download_trade_days()
        if getattr(self.config, "download_etf_market", False):
            self.download_etf_market_data(incremental=incremental)
        elif getattr(self.config, "download_index_market", False):
            self.download_index_market_data(incremental=incremental)
        elif self.config.download_market:
            self.download_market_data(incremental=incremental)
        if self.config.download_daily_basic:
            if getattr(self.config, 'download_index_daily_basic', False):
                self.download_index_daily_basic_data(incremental=incremental)
            else:
                self.download_daily_basic_data(incremental=incremental)
        if self.config.download_industry:
            self.download_industry_data()
        if self.config.download_index:
            self.download_index_data(incremental=incremental)
        if self.config.download_st_info:
            self.download_st_info()
        if self.config.download_finance:
            self.download_financial_data(incremental=incremental)
    


def cmd_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type = str, required = True)
    parser.add_argument('-l', '--log', type = str, required = False)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = cmd_parser()
    with open(args.config) as f:
        import yaml
        config = yaml.load(f, Loader = yaml.FullLoader)
        if args.log is None:
            args.log = './logs/download.log'
        logger = get_logger(f'./{args.log}')
        dl = Downloader(**config, logger = logger)
        dl.process()
