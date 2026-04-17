import os, sys
import pandas as pd
import numpy as np
import dataclasses
import copy
from dataclasses import dataclass, field, asdict
import argparse
from datetime import datetime, timedelta, date
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
sys.path.insert(0, ".")

from config.log_utils import get_logger


class Transformer:
    _DEFAUL_FOLDER_PATHS = {
        'BaseData': 'BaseData',
        'industry': 'industry',
        'BARRA': 'BARRA',
        'BARRACOV': 'BARRACOV',
        'index': 'index',
        'suspend': 'suspend',
        'next': 'next',
        'return': 'return',
        'returnBP': 'returnBP',
        'TWAP': 'TWAP'
    }

    @dataclasses.dataclass
    class Config:
        base_data_path: str
        upath: str
        start_date: int 
        end_date: int
        fields: dict = dataclasses.field(default_factory = dict)
        finance_fields: dict = dataclasses.field(default_factory = dict)
        index: dict = dataclasses.field(default_factory = dict)  # 指数名 -> Tushare 代码，用于 calc_index
        # 滚动已实现波动率：见 calc_volatility（无前瞻，用于 hold 波动率缩放等）
        volatility: dict = dataclasses.field(default_factory = dict)
        # True：仅 ETF 窄宇宙，跳过行业/指数成分权重/ST 真实逻辑，写入占位文件
        etf_mode: bool = False


    def __init__(self, **config):
        logger = None
        if 'logger' in config:
            logger = config['logger']

        self.init_logger(logger)

        filtered_config = self.filter_params(self.Config, config)
        self.config = self.Config(**filtered_config)

        self.folder_paths = copy.deepcopy(Transformer._DEFAUL_FOLDER_PATHS)


    def init_logger(self, logger):
        if logger == None:
            class_name = type(self).__name__
            self.logger = get_logger(f'./{class_name}.log')
        else:
            self.logger = logger


    def filter_params(self, data_class, data):
        fields = data_class.__dataclass_fields__.keys()
        return {k:v for k, v in data.items() if k in fields}


    def load_tradingdays(self):
        file_path = os.path.join(self.config.base_data_path, 'tradedays.txt') 
        self.tradingdays = []
        with open(file_path, 'r') as f:
            for line in f.readlines():
                line = line.strip('\n').strip()
                if line:  # 确保不是空字符串
                    try:
                        day = int(line)
                        self.tradingdays.append(day)
                    except ValueError:
                        self.logger.warning(f'Invalid trading day format: {line}')
        self.logger.info(f'load_tradingdays {len(self.tradingdays)} days')
   

    def is_tradingday(self, date):
        date = int(date)
        return date in self.tradingdays

    
    def read_base_data(self, current, prefix = 'market'):
        year = str(current)[:4]
        month = str(current)[4:6]
        day = str(current)[6:8]

        if not self.is_tradingday(current):
            return False, None 

        file_path = os.path.join(self.config.base_data_path, prefix, year, month, day, f"{year}-{month}-{day}.txt")
        try:
            data = pd.read_csv(file_path, sep='\t')
            return True, data
        except FileNotFoundError:
            self.logger.warning(f"File not found: {file_path}")
            return False, None
        except Exception as e:
            self.logger.warning(f"Error reading file {file_path}: {str(e)}")
            return False, None
 

    def read_index_data(self, current, index = 'ZZ500', prefix = 'index'):
        year = current.strftime('%Y')
        month = current.strftime('%m')
        day = current.strftime('%d')
        date_int = int(f'{year}{month}{day}')
        if not self.is_tradingday(date_int):
            return False, None 

        file_path = os.path.join(self.config.base_data_path, prefix, year, month, f"{index}-{year}-{month}.txt")
        try:
#            self.logger.info(f'reading file {file_path}') 
            data = pd.read_csv(file_path, sep='\t')
            return True, data
        except FileNotFoundError:
            self.logger.warning(f"File not found: {file_path}")
            return False, None
        except Exception as e:
            self.logger.warning(f"Error reading file {file_path}: {str(e)}")
            return False, None


    def calc_base_info(self, incremental=True):
        """
        计算基础信息（日期和标的列表）
        
        Args:
            incremental: 是否启用增量模式，默认True
        """
        start = datetime.strptime(str(self.config.start_date), '%Y%m%d')
        end = datetime.strptime(str(self.config.end_date), '%Y%m%d')
        
        dates, tickers = [], []

        # 增量模式：加载已有的日期和标的列表
        dates_file = os.path.join(self.config.upath, 'dates.npy')
        tickers_file = os.path.join(self.config.upath, 'tickers.npy')
        
        # 关键：增量场景下，后续字段拷贝需要“旧列顺序”的 ticker 列表做映射
        # 不能在保存新 tickers.npy 后再读取，否则会把旧 npy 的列当成新顺序解释，造成历史字段错位。
        self.prev_tickers_list = []
        if incremental and os.path.exists(dates_file) and os.path.exists(tickers_file):
            existing_dates = set(np.load(dates_file, allow_pickle=True).tolist())
            self.prev_tickers_list = np.load(tickers_file, allow_pickle=True).tolist()
            existing_tickers = set(self.prev_tickers_list)
            self.logger.info(f'loaded existing dates: {len(existing_dates)}, existing tickers: {len(existing_tickers)}')
        else:
            existing_dates = set()
            existing_tickers = set()
            self.prev_tickers_list = []

        tickers = set(tickers)
        dates = set(dates)
        
        # 合并已有数据
        dates.update(existing_dates)
        tickers.update(existing_tickers)
        
        current = start
        while current <= end:
            current_str = int(current.strftime('%Y%m%d'))
            st, data = self.read_base_data(current_str)
            if not st:
                current += timedelta(days=1)
                continue 
            if current_str not in dates:
                dates.add(current_str)
            tickers.update(data['ts_code'])
            current += timedelta(days=1)
        
        self.dates, self.tickers = sorted(dates), sorted(tickers)
        
        np.save(os.path.join(self.config.upath, 'dates.npy'), np.array(self.dates, dtype=int))
        np.save(os.path.join(self.config.upath, 'tickers.npy'), np.array(self.tickers, dtype=object))
        self.logger.info(f'finished calc_base_info: total dates={len(self.dates)}, total tickers={len(self.tickers)}')


    def calc_suspend(self):
        filename = os.path.join(self.config.upath, 'BaseData', 'open.npy')
        data = np.load(filename, allow_pickle = True)
        suspend = np.where(np.isnan(data), 0, 1)
        filedir = os.path.join(self.config.upath, 'ALLEF')
        if not os.path.exists(filedir):
            os.makedirs(filedir)

        np.save(os.path.join(self.config.upath, 'BaseData', 'suspend.npy'), suspend.astype(bool))  # Save suspend mask array
        self.logger.info(f'finished calc_suspend')
        return


    def calc_next_valid(self):
        filedir = os.path.join(self.config.upath, 'ALLEF')
        if not os.path.exists(filedir):
            os.makedirs(filedir)

        filename = os.path.join(self.config.upath, 'BaseData', 'suspend.npy')
        suspend = np.load(filename, allow_pickle = True)
       
        # 当天的features对齐明天是否交易，即明天到后天的label是否有效
        valid = np.ones_like(suspend)
        valid[:-1, ...] = suspend[1:, ...]

        filename = os.path.join(filedir, 'valid.npy')
        np.save(filename, valid.astype(bool))
        self.logger.info(f'finished calc_next_valid')
        return 


    def calc_valid(self):
        self.calc_suspend()
        self.calc_next_valid()
        return


    def _precompute_indices(self):
        """预计算日期和标的索引"""
        self.date_to_index = {d: idx for idx, d in enumerate(self.dates)}
        self.ticker_to_index = {tkr: idx for idx, tkr in enumerate(self.tickers)}


    def _batch_load_data(self, date, data_type = 'market'):
        """
        批量加载单日所有字段数据
        
        Args:
            date: 日期对象
            data_type: 数据类型，'market'时会自动merge daily_basic数据
        
        Returns:
            (current_date_int, dataframe) 或 (None, None)
        """
        date_str = date.strftime('%Y%m%d')
        current = int(date_str)

        if data_type == 'market' and not self.is_tradingday(current):
            return None, None

        try:
            year = date_str[:4]
            month = date_str[4:6]
            day = date_str[6:8]
            
            # 加载market数据 - 跨平台路径
            file_path = os.path.join(self.config.base_data_path, data_type, year, month, day, f"{year}-{month}-{day}.txt")
            df = pd.read_csv(file_path, sep='\t')
            
            # 如果是market数据，尝试merge daily_basic数据
            if data_type == 'market':
                daily_basic_path = os.path.join(self.config.base_data_path, 'daily_basic', year, month, day, f"{year}-{month}-{day}.txt")
                if os.path.exists(daily_basic_path):
                    try:
                        daily_basic = pd.read_csv(daily_basic_path, sep='\t')
                        if not daily_basic.empty:
                            # 检查是否有重复列（除了merge key）
                            merge_keys = ['ts_code', 'trade_date']
                            common_cols = set(df.columns) & set(daily_basic.columns) - set(merge_keys)
                            if common_cols:
                                # 如果有重复列，重命名daily_basic的列（除了merge key）
                                rename_dict = {col: f'{col}_basic' for col in common_cols}
                                daily_basic = daily_basic.rename(columns=rename_dict)
                                self.logger.debug(f'renamed {len(common_cols)} duplicate columns in daily_basic for {date_str}')
                            
                            # 合并daily_basic数据，使用left join保留所有market数据
                            df = pd.merge(df, daily_basic, how='left', on=merge_keys)
                            self.logger.debug(f'merged daily_basic data for {date_str}')
                    except Exception as e:
                        self.logger.warning(f"Failed to load/merge daily_basic for {date_str}: {str(e)}")
                        # 即使daily_basic失败，也继续使用market数据
            
            return current, df
        except Exception as e:
            self.logger.warning(f"Failed to load {date_str}: {str(e)}")
            return None, None


    def _process_batch_data(self, fields, incremental=True, field_name=''):
        """
        向量化数据处理优化
        
        Args:
            fields: 字段字典
            incremental: 是否启用增量模式
            field_name: 字段名称，用于加载已有数据
        """
        normal_fields = list(fields.values())
        field_index = {f: i for i, f in enumerate(normal_fields)}
        data_cube = np.full((len(self.dates), len(self.tickers), len(normal_fields)), np.nan, np.float32)

        # 增量模式：加载已有数据
        existing_dates_set = set()
        # 使用 calc_base_info 阶段保存的“旧 ticker 顺序”
        existing_tickers_list = list(getattr(self, 'prev_tickers_list', []) or [])
        if incremental:
            filedir = os.path.join(self.config.upath, self.folder_paths['BaseData'])
            first_field_name = list(fields.keys())[0] if fields else None
            if first_field_name:
                existing_file = os.path.join(filedir, f'{first_field_name}.npy')
                if os.path.exists(existing_file):
                    existing_data = np.load(existing_file, allow_pickle=True)
                    existing_ticker_count = existing_data.shape[1] if len(existing_data.shape) > 1 else 0
                    existing_date_count = existing_data.shape[0]
                    
                    # 创建ticker映射：从旧ticker索引到新ticker索引
                    ticker_mapping = {}
                    if existing_tickers_list:
                        for old_idx, old_ticker in enumerate(existing_tickers_list):
                            if old_ticker in self.ticker_to_index:
                                ticker_mapping[old_idx] = self.ticker_to_index[old_ticker]
                    
                    # 加载所有字段的已有数据
                    for i, (name, field) in enumerate(fields.items()):
                        existing_file = os.path.join(filedir, f'{name}.npy')
                        if os.path.exists(existing_file):
                            existing_field_data = np.load(existing_file, allow_pickle=True)
                            existing_field_date_count = existing_field_data.shape[0]
                            existing_field_ticker_count = existing_field_data.shape[1] if len(existing_field_data.shape) > 1 else 0
                            
                            # 如果维度完全匹配，直接复制
                            if existing_field_data.shape == (len(self.dates), len(self.tickers)):
                                data_cube[:, :, i] = existing_field_data
                                self.logger.info(f'loaded existing data for field {name}')
                                if i == 0:
                                    existing_dates_set = set(self.dates)
                            # 如果日期维度匹配或更小，且ticker维度匹配，复制已有日期范围的数据
                            elif existing_field_date_count <= len(self.dates) and existing_field_ticker_count == len(self.tickers):
                                data_cube[:existing_field_date_count, :, i] = existing_field_data
                                if i == 0:
                                    existing_dates_set = set(self.dates[:existing_field_date_count])
                                    self.logger.info(f'loaded partial existing data for field {name}, existing dates: {len(existing_dates_set)}')
                            # 如果ticker数量也变化了，需要映射
                            elif existing_field_date_count <= len(self.dates) and ticker_mapping:
                                # 只复制能映射的ticker数据
                                for old_idx, new_idx in ticker_mapping.items():
                                    if old_idx < existing_field_ticker_count:
                                        data_cube[:existing_field_date_count, new_idx, i] = existing_field_data[:existing_field_date_count, old_idx]
                                if i == 0:
                                    existing_dates_set = set(self.dates[:existing_field_date_count])
                                    self.logger.info(f'loaded mapped existing data for field {name}, mapped {len(ticker_mapping)} tickers, existing dates: {len(existing_dates_set)}')

        date_range = pd.date_range(
            start=datetime.strptime(str(self.config.start_date), '%Y%m%d'),
            end=datetime.strptime(str(self.config.end_date), '%Y%m%d'),
            freq='D'
        )

        with ProcessPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(self._batch_load_data, date): date for date in date_range}

            for future in tqdm(as_completed(futures), total=len(futures), desc="Loading Data"):
                current, df = future.result()
                if df is None or current not in self.date_to_index:
                    continue

                date_idx = self.date_to_index[current]
                
                # 增量模式：如果该日期已有数据，跳过
                if incremental:
                    if current in existing_dates_set:
                        continue
                    # 或者检查该日期是否已有非NaN数据
                    if not np.isnan(data_cube[date_idx, 0, 0]).all():
                        continue

                # 向量化处理：先获取所有有效ticker的索引
                valid_ticks = df['ts_code'].map(self.ticker_to_index).dropna()
                tick_indices = valid_ticks.astype(int).values
                tickers = valid_ticks.index

                # 批量填充字段数据
                for i, field in enumerate(normal_fields):
                    if field in df.columns:
                        values = df.loc[tickers, field].values.astype(np.float32)
                        data_cube[date_idx, tick_indices, i] = values

        return data_cube, field_index


    def calc_market_fields(self, incremental=True):
        """
        新版字段计算入口
        
        Args:
            incremental: 是否启用增量模式，默认True
        """
        self._precompute_indices()

        # 分离字段类型
        normal_fields = {}
        for name, field in self.config.fields.items():
            normal_fields[name] = field

        data_cube, field_index = self._process_batch_data(normal_fields, incremental=incremental, field_name='market')

        # 保存普通字段
        filedir = os.path.join(self.config.upath, self.folder_paths['BaseData'])
        os.makedirs(filedir, exist_ok=True)

        for name, field in normal_fields.items():
            if field in field_index:
                np.save(os.path.join(filedir, f'{name}.npy'), data_cube[:, :, field_index[field]])
                self.logger.info(f'transformed {name} from {field}')

        return


    def calc_last_tradingday(self, df):
        trade_dates_set = set(self.dates)

        def get_trade_date(ann_date):
            if ann_date in trade_dates_set:
                return ann_date
            else:
                # 找到上一个交易日
                previous_trade_dates = [date for date in self.dates if date < ann_date]
                if previous_trade_dates:
                    return max(previous_trade_dates)
                else:
                    return None  # 如果没有上一个交易日，返回 None

        # 应用函数计算 trade_date
        df['dates'] = df['ann_date'].apply(get_trade_date)
        return df


    def _process_finance_data(self, fields, incremental=True):
        """
        向量化数据处理优化
        
        Args:
            fields: 字段字典
            incremental: 是否启用增量模式
        """
        self._precompute_indices()

        normal_fields = list(fields.values())
        field_index = {f: i for i, f in enumerate(normal_fields)}
        data_cube = np.full((len(self.dates), len(self.tickers), len(normal_fields)), np.nan, np.float32)

        # 增量模式：加载已有数据
        existing_dates_set = set()
        # 使用 calc_base_info 阶段保存的“旧 ticker 顺序”
        existing_tickers_list = list(getattr(self, 'prev_tickers_list', []) or [])
        if incremental:
            filedir = os.path.join(self.config.upath, self.folder_paths['BaseData'])
            first_field_name = list(fields.keys())[0] if fields else None
            if first_field_name:
                existing_file = os.path.join(filedir, f'{first_field_name}.npy')
                if os.path.exists(existing_file):
                    existing_data = np.load(existing_file, allow_pickle=True)
                    existing_ticker_count = existing_data.shape[1] if len(existing_data.shape) > 1 else 0
                    existing_date_count = existing_data.shape[0]
                    
                    # 创建ticker映射：从旧ticker索引到新ticker索引
                    ticker_mapping = {}
                    if existing_tickers_list:
                        for old_idx, old_ticker in enumerate(existing_tickers_list):
                            if old_ticker in self.ticker_to_index:
                                ticker_mapping[old_idx] = self.ticker_to_index[old_ticker]
                    
                    # 加载所有字段的已有数据
                    for i, (name, field) in enumerate(fields.items()):
                        existing_file = os.path.join(filedir, f'{name}.npy')
                        if os.path.exists(existing_file):
                            existing_field_data = np.load(existing_file, allow_pickle=True)
                            existing_field_date_count = existing_field_data.shape[0]
                            existing_field_ticker_count = existing_field_data.shape[1] if len(existing_field_data.shape) > 1 else 0
                            
                            # 如果维度完全匹配，直接复制
                            if existing_field_data.shape == (len(self.dates), len(self.tickers)):
                                data_cube[:, :, i] = existing_field_data
                                self.logger.info(f'loaded existing finance data for field {name}')
                                if i == 0:
                                    existing_dates_set = set(self.dates)
                            # 如果日期维度匹配或更小，且ticker维度匹配，复制已有日期范围的数据
                            elif existing_field_date_count <= len(self.dates) and existing_field_ticker_count == len(self.tickers):
                                data_cube[:existing_field_date_count, :, i] = existing_field_data
                                if i == 0:
                                    existing_dates_set = set(self.dates[:existing_field_date_count])
                                    self.logger.info(f'loaded partial existing finance data for field {name}, existing dates: {len(existing_dates_set)}')
                            # 如果ticker数量也变化了，需要映射
                            elif existing_field_date_count <= len(self.dates) and ticker_mapping:
                                # 只复制能映射的ticker数据
                                for old_idx, new_idx in ticker_mapping.items():
                                    if old_idx < existing_field_ticker_count:
                                        data_cube[:existing_field_date_count, new_idx, i] = existing_field_data[:existing_field_date_count, old_idx]
                                if i == 0:
                                    existing_dates_set = set(self.dates[:existing_field_date_count])
                                    self.logger.info(f'loaded mapped existing finance data for field {name}, mapped {len(ticker_mapping)} tickers, existing dates: {len(existing_dates_set)}')

        # 从finance_all.csv文件加载数据（新的存储格式）
        finance_file = os.path.join(self.config.base_data_path, 'finance', 'finance_all.csv')
        
        if not os.path.exists(finance_file):
            self.logger.warning(f'Finance file not found: {finance_file}, skipping finance data processing')
            return data_cube, field_index
        
        try:
            df = pd.read_csv(finance_file, sep='\t')
            self.logger.info(f'Loaded finance data from {finance_file}, shape = {df.shape}')
        except Exception as e:
            self.logger.error(f'Failed to load finance data from {finance_file}: {e}')
            return data_cube, field_index
        
        if df.empty:
            self.logger.warning('Finance data is empty')
            return data_cube, field_index
        
        # 数据去重和排序
        # update_flag字段可能不存在，需要检查
        sort_columns = ['end_date', 'ts_code', 'ann_date']
        if 'update_flag' in df.columns:
            sort_columns.append('update_flag')
        df = df.sort_values(by=sort_columns)
        df = df.drop_duplicates(subset=['ann_date', 'ts_code', 'end_date'], keep='last')
        df = df.drop_duplicates(subset=['ts_code', 'end_date'], keep='first')
        
        # 计算对应的交易日
        df = self.calc_last_tradingday(df)
        
        # 增量模式：确定需要处理的数据
        if incremental and existing_dates_set:
            # 只处理不在已有日期集合中的数据
            # 但finance数据是按end_date和ann_date的，需要映射到交易日
            # 为了简化，我们检查每个交易日是否已有数据
            df_to_process = df[~df['dates'].isin(existing_dates_set)].copy()
            self.logger.info(f'Incremental mode: processing {len(df_to_process)} rows (out of {len(df)} total)')
        else:
            df_to_process = df.copy()
        
        # 向量化处理：先获取所有有效ticker的索引
        processed_dates = set()
        for tradingday in df_to_process['dates'].unique():
            if pd.isna(tradingday) or tradingday not in self.date_to_index:
                continue
            
            date_idx = self.date_to_index[tradingday]
            
            # 增量模式：检查该日期是否已有非NaN数据（对于第一个字段）
            # 如果已有数据，跳过该日期
            if incremental and len(normal_fields) > 0:
                # 检查该日期是否已有非NaN数据
                if not np.isnan(data_cube[date_idx, :, 0]).all():
                    continue
            
            part_df = df_to_process[df_to_process['dates'] == tradingday].reset_index(drop=True)
            if part_df.empty:
                continue
            
            valid_ticks = part_df['ts_code'].map(self.ticker_to_index).dropna()
            if valid_ticks.empty:
                continue
            
            tick_indices = valid_ticks.astype(int).values
            tickers = valid_ticks.index

            # 批量填充字段数据
            for i, field in enumerate(normal_fields):
                if field in part_df.columns:
                    values = part_df.loc[tickers, field].values.astype(np.float32)
                    data_cube[date_idx, tick_indices, i] = values
            
            processed_dates.add(tradingday)
        
        self.logger.info(f'Processed finance data for {len(processed_dates)} trading days')
        
        return data_cube, field_index


    def calculate_distance(self, arr):
        distances = np.full_like(arr, np.nan, dtype=float)

        # For each ticker (column)
        for col in range(arr.shape[1]):
            # Get the column data
            col_data = arr[:, col]

            # Find indices of non-NaN values
            non_nan_indices = np.where(~np.isnan(col_data))[0]

            if len(non_nan_indices) > 0:
                # For each position in the column
                for i in range(arr.shape[0]):
                    # Find the index of the previous non-NaN value
                    prev_non_nan = non_nan_indices[non_nan_indices < i]

                    if len(prev_non_nan) > 0:
                        # Calculate distance to the previous non-NaN value
                        distances[i, col] = i - prev_non_nan[-1]
        m, n = distances.shape

        # For each column (n dimension)
        for j in range(n):
            # For each row (m dimension), starting from the second row
            if np.isnan(distances[0, j]):
                distances[0, j] = 0

            for i in range(1, m):
                # If current value is NaN, fill with previous value + 1
                if np.isnan(distances[i, j]):
                    distances[i, j] = distances[i-1, j] + 1

#        distances = np.where(np.isnan(arr), distances, 0)
        return distances


    def calc_finance_fields(self, incremental=True):
        """
        新版字段计算入口
        
        Args:
            incremental: 是否启用增量模式，默认True
        """
        self._precompute_indices()

        # 分离字段类型
        normal_fields = {}
        for name, field in self.config.finance_fields.items():
            normal_fields[name] = field

        data_cube, field_index = self._process_finance_data(normal_fields, incremental=incremental)

        filedir = os.path.join(self.config.upath, self.folder_paths['BaseData'])
        os.makedirs(filedir, exist_ok=True)

        # 计算ann_distance
        distance = self.calculate_distance(data_cube[:, :, 0])
        np.save(os.path.join(filedir, f'ann_distance.npy'), distance)
        self.logger.info(f'transformed ann_distance from eps result, shape = {distance.shape}')

        # 保存普通字段
        for i in range(1, data_cube.shape[0]):
            # 检查当前行是否为 NaN，并用前一行的值填充
            mask = np.isnan(data_cube[i])
            data_cube[i][mask] = data_cube[i-1][mask]

        for name, field in normal_fields.items():
            if field in field_index:
                np.save(os.path.join(filedir, f'{name}.npy'), data_cube[:, :, field_index[field]])
                self.logger.info(f'transformed {name} from {field}, shape = {data_cube[:,:,0].shape}')
 
        return


    def calc_open_return(self):
        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'open.npy')
        open = np.load(filename, allow_pickle = True)
        
        open_ret = np.zeros_like(open)
        open_ret[1:, ...] = open[1:, ...] / open[:-1, ...]

        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'open_ret.npy')
        np.save(filename, open_ret)
        return
 

    def calc_close_open_return(self):
        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'open.npy')
        open = np.load(filename, allow_pickle = True)
 
        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'close_prev.npy')
        close_prev = np.load(filename, allow_pickle = True)
        
        close_open_ret = open / close_prev

        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'close_open_ret.npy')
        np.save(filename, close_open_ret)
        return
 

    def calc_close_return(self):
        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'pct_chg.npy')
        pct_chg = np.load(filename, allow_pickle = True)

        close_ret = np.zeros_like(pct_chg)
        close_ret = pct_chg / 100 + 1

        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'close_ret.npy')
        np.save(filename, close_ret)
        return


    def calc_vwap_return(self):
        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'amount.npy')
        amount = np.load(filename, allow_pickle = True)

        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'vol.npy')
        vol = np.load(filename, allow_pickle = True)

        vwap =  amount * 1000 / (vol * 100)
        
        vwap_ret = np.zeros_like(vwap)
        vwap_ret[1:, ...] = vwap[1:, ...] / vwap[:-1, ...]

        filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], 'vwap_ret.npy')
        np.save(filename, vwap_ret)
        return

 
    def calc_base_return(self):
        self.calc_open_return()
        self.calc_close_open_return()
        self.calc_close_return()
        self.calc_vwap_return()
        return


    # 当天的feature对齐明天的收盘信息
    def calc_nextday_return(self):
        filedir = os.path.join(self.config.upath, self.folder_paths['next'])
        if not os.path.exists(filedir):
            os.makedirs(filedir)

        for label in ['open_ret', 'close_open_ret', 'close_ret', 'vwap_ret']:
            filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], f'{label}.npy')
            data = np.load(filename, allow_pickle = True) - 1
            data[:-1, ...] = data[1:, ...]
            filename = os.path.join(filedir, f'{label}.npy')
            np.save(filename, data)
        return


    # days = 2 表示 明天到后天的ret
    def calc_label_return(self, days = 2):
        filedir = os.path.join(self.config.upath, self.folder_paths['return'])
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        
        for label in ['open_ret', 'close_ret', 'vwap_ret']:
            filename = os.path.join(self.config.upath, self.folder_paths['BaseData'], f'{label}.npy')
            data = np.load(filename, allow_pickle = True)
            result = data.copy()
            result[:-2, ...] = result[2:, ...]
            for day in range(3, days + 1):
                data_tmp = data.copy() 
                data_tmp[:-day, ...] = data_tmp[day:, ...]
                result = result * data_tmp
            result = result - 1
            filename = os.path.join(filedir, f'{label}_{days}d.npy')
            np.save(filename, result)
            self.logger.info(f'finished calc_label_return for {days} days, saved to {filename}')
            if days == 2:
                filename = os.path.join(filedir, f'{label}.npy')
                np.save(filename, result)

        return


    def calc_returns(self):
        self.calc_base_return()
        self.calc_nextday_return()
        self.calc_label_return(days = 2)
        self.calc_label_return(days = 3)
        self.calc_label_return(days = 4)
        self.calc_label_return(days = 5)
        self.calc_label_return(days = 6)
        self.calc_label_return(days = 7)
        self.calc_label_return(days = 8)
        self.calc_label_return(days = 9)
        self.calc_label_return(days = 10)
        self.calc_label_return(days = 15)
        self.calc_label_return(days = 21)
        return


    def calc_volatility(self):
        """
        滚动已实现波动率（日收益标准差），**无前瞻**：第 i 行仅使用第 i-1 日及之前的收益。

        BaseData 中 close_ret / vwap_ret 为毛收益率（1+r），此处用 r = gross - 1。
        对每一列：vol[i] = std(r[i-window : i])，即 rolling(window).std().shift(1)。

        输出文件（float32）：
          - rollvol_close_w{W}.npy / rollvol_vwap_w{W}.npy
        兼容：close_volatility.npy / vwap_volatility.npy 与「第一个 window、对应 source」一致。

        配置（self.config.volatility）：
          windows: 整数或列表，默认 [20]
          sources: ['close', 'vwap'] 子集，默认两者都算
          min_periods: 可选；默认 max(2, window // 4)
        """
        vol_cfg = getattr(self.config, 'volatility', None) or {}
        if isinstance(vol_cfg, dict):
            windows = vol_cfg.get('windows', [20])
            sources = vol_cfg.get('sources', ['close', 'vwap'])
            min_periods_override = vol_cfg.get('min_periods')
        else:
            windows = [20]
            sources = ['close', 'vwap']
            min_periods_override = None

        if isinstance(windows, int):
            windows = [windows]
        if not windows:
            windows = [20]
        windows = sorted(set(int(w) for w in windows if int(w) > 1))

        if isinstance(sources, str):
            sources = [sources]
        sources = [s.lower() for s in sources if s]
        if not sources:
            sources = ['close', 'vwap']

        base_data_dir = os.path.join(self.config.upath, self.folder_paths['BaseData'])
        vwap_ret_file = os.path.join(base_data_dir, 'vwap_ret.npy')
        close_ret_file = os.path.join(base_data_dir, 'close_ret.npy')

        gross = {}
        if 'vwap' in sources:
            try:
                gross['vwap'] = np.load(vwap_ret_file, allow_pickle=True).astype(np.float64)
            except FileNotFoundError as e:
                self.logger.error(f"vwap_ret not found for calc_volatility: {e}")
        if 'close' in sources:
            try:
                gross['close'] = np.load(close_ret_file, allow_pickle=True).astype(np.float64)
            except FileNotFoundError as e:
                self.logger.error(f"close_ret not found for calc_volatility: {e}")

        if not gross:
            self.logger.error('calc_volatility: no return arrays loaded, skip')
            return

        first_saved = {}  # source -> (window, array) for legacy filenames

        for src, g in gross.items():
            simple_r = g - 1.0
            n_rows, n_cols = simple_r.shape
            for w in windows:
                min_p = min_periods_override if min_periods_override is not None else max(2, w // 4)
                min_p = min(min_p, w)
                # 按日 rolling 后 shift(1)：第 i 行只用 r[0:i] 中最后 w 个有效日
                df = pd.DataFrame(simple_r)
                vol_df = df.rolling(window=w, min_periods=min_p).std().shift(1)
                vol = np.ascontiguousarray(vol_df.values, dtype=np.float32)
                out_name = f'rollvol_{src}_w{w}.npy'
                np.save(os.path.join(base_data_dir, out_name), vol)
                self.logger.info(
                    f'calc_volatility: saved {out_name} shape={vol.shape} window={w} min_periods={min_p} (no look-ahead)'
                )
                if src not in first_saved:
                    first_saved[src] = (w, vol)

        # 兼容旧文件名（与首个 window 对齐）
        for src, (w, vol) in first_saved.items():
            legacy = 'close_volatility.npy' if src == 'close' else 'vwap_volatility.npy'
            np.save(os.path.join(base_data_dir, legacy), vol)
            self.logger.info(f'calc_volatility: legacy alias {legacy} <= rollvol_{src}_w{w}.npy')

        return

  
    def calc_industry(self):
        industry_df = pd.read_csv(os.path.join(self.config.base_data_path, 'industry.csv'))

        l1_industry_idx = pd.read_csv(os.path.join(self.config.base_data_path, 'L1_industry_idx.csv'))
        l2_industry_idx = pd.read_csv(os.path.join(self.config.base_data_path, 'L2_industry_idx.csv'))

        # 将整型日期转换为日期格式
        start_date = pd.to_datetime(str(self.config.start_date), format='%Y%m%d')
        end_date = pd.to_datetime(str(self.config.end_date), format='%Y%m%d')

        # 生成日期范围
        date_range = pd.date_range(start=start_date, end=end_date)

        # 创建一个DataFrame来存储结果
        l1_industry = pd.DataFrame(index=self.dates, columns=self.tickers)
        l2_industry = pd.DataFrame(index=self.dates, columns=self.tickers)

        # 向量化处理
        for ticker in self.tickers:
            ticker_info = industry_df[industry_df['ts_code'] == ticker]
            if not ticker_info.empty:
                # 将日期转换为整数以便比较
                in_date = int(ticker_info['in_date'].values[0])
                out_date_val = ticker_info['out_date'].values[0]
                has_out_date = not (pd.isna(out_date_val) or out_date_val == '' or out_date_val is None)
                
                if has_out_date:
                    out_date = int(out_date_val)
                else:
                    out_date = None
                
                # 过滤出有效的日期范围
                dates_array = np.array(self.dates)
                in_date_valid = dates_array >= in_date
                if out_date is not None:
                    out_date_valid = dates_array <= out_date
                    valid_dates = in_date_valid & out_date_valid
                else:
                    valid_dates = in_date_valid

                # 获取一级和二级行业
                primary_industry = ticker_info['l1_code'].values[0]  # 假设有industry列
                idx = l1_industry_idx[l1_industry_idx['index_code'] == primary_industry]['idx'].values
                if len(idx) > 0:
                    # 使用有效的日期索引
                    valid_date_indices = dates_array[valid_dates]
                    l1_industry.loc[valid_date_indices, ticker] = idx[0]


                secondary_industry = ticker_info['l2_code'].values[0]  # 假设有second_industry列
                idx = l2_industry_idx[l2_industry_idx['index_code'] == secondary_industry]['idx'].values
                if len(idx) > 0:
                    valid_date_indices = dates_array[valid_dates]
                    l2_industry.loc[valid_date_indices, ticker] = idx[0]

        filedir = os.path.join(self.config.upath, self.folder_paths['industry'])
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        filename = os.path.join(filedir, 'industry.npy')
        np.save(filename, l1_industry.to_numpy().astype(float))
        
        filename = os.path.join(filedir, 'trindustry.npy')
        np.save(filename, l2_industry.to_numpy().astype(float))
        return
    

    def calc_index(self, index_name):
        start = datetime.strptime(str(self.config.start_date), '%Y%m%d')
        end = datetime.strptime(str(self.config.end_date), '%Y%m%d')
        
        data_frames = []
        current = start
        while current <= end:
            st, data = self.read_index_data(current, index = index_name, prefix = 'index')
            if not st:
                current += timedelta(days=1)
                continue 

            current += timedelta(days=1)
        
            data_frames.append(data)

        # 合并所有 DataFrame
        all_data = pd.concat(data_frames)
        
        all_data = all_data[['con_code', 'trade_date', 'weight']]

        # 使用 pivot_table 创建一个透视表
        pivot_table = all_data.pivot_table(index='trade_date', columns='con_code', values='weight', fill_value=np.nan)

        # 根据 dates 和 tickers 重新排列数据
        df = pivot_table.reindex(self.dates, fill_value=np.nan).reindex(columns=self.tickers, fill_value=np.nan)
        
        # fillna
        df = df.ffill()

        data_array = df.values
        
        filedir = os.path.join(self.config.upath, index_name)
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        filepath = os.path.join(self.config.upath, index_name, 'weight.npy')
        np.save(filepath, data_array)
        return
    

    # 预处理每只股票的ST变更历史（仅处理“ST”标记的变更）
    def preprocess_st_changes_from_df(self, st_df, tickers):
        st_changes_dict = {}
        
        for ticker in tickers:
            name_changes = st_df[st_df['ts_code'] == ticker]
 
            if name_changes.empty:
                continue
           
            # 过滤出包含“ST”的变更记录
            st_changes = name_changes[name_changes['change_reason'].str.contains('ST', na=False)]
            
            if st_changes.empty:
                continue

            # 将变更历史记录转换为日期范围和股票是否为ST的字典
            st_changes_dict[ticker] = []
            for _, row in st_changes.iterrows():
                start_date = pd.to_datetime(str(int(row['start_date'])))
                if pd.isna(row['end_date']) or row['end_date'] is None or row['end_date'] == '':
                    end_date = None
                else:
                    end_date_str = str(int(row['end_date']))  # 转换为整数后再转换为字符串
                    end_date = pd.to_datetime(end_date_str, format='%Y%m%d') if end_date_str else None
                st_changes_dict[ticker].append((start_date, end_date))
        
        return st_changes_dict


    # 判断某些日期是否是ST
    def is_st_on_dates(self, st_changes_dict, tickers, dates):
        # 将日期从int转换为datetime
        dates = pd.to_datetime(dates.astype(str), format='%Y%m%d')
        
        # 初始化一个空的ST矩阵
        st_matrix = np.zeros((len(dates), len(tickers)))
        
        # 对每只股票和每个日期进行判断
        for i, ticker in enumerate(tickers):
            st_changes = st_changes_dict.get(ticker, [])
            
            # 将变更历史的起始和结束日期转为numpy数组
            start_dates = np.array([change[0] for change in st_changes])
            end_dates = np.array([change[1] for change in st_changes])
            
            # 对每个变更区间进行判断
            for start_date, end_date in zip(start_dates, end_dates):
                if end_date is None:
                    # 如果没有end_date，只有start_date条件
                    mask = (dates >= start_date)
                else:
                    # 否则，检查start_date和end_date之间
                    mask = (dates >= start_date) & (dates <= end_date)
                
                st_matrix[mask, i] = 1  # 对于在变更区间内的日期，标记为1
        return st_matrix


    # 生成股票在多个日期是否为ST的矩阵
    def calc_st(self):
        # 从文件加载ST历史数据
        filename = os.path.join(self.config.base_data_path, 'st_info.csv')

        st_df = pd.read_csv(filename)
        
        # 预处理每只股票的ST变更历史
        st_changes_dict = self.preprocess_st_changes_from_df(st_df, self.tickers)
        
        # 使用向量化方法生成ST矩阵
        st_matrix = self.is_st_on_dates(st_changes_dict, self.tickers, np.array(self.dates))
        
        filename = os.path.join(self.config.upath, 'ALLEF', 'st.npy')
        np.save(filename, st_matrix.astype(bool))
        self.logger.info(f'finished calc_st, shape = {st_matrix.shape}, saved to {filename}')
        return


    def calc_other_meta(self):
        if getattr(self.config, 'etf_mode', False):
            self._calc_other_meta_etf()
            return
        self.calc_industry()
        # 根据配置计算指数成分股权重，未配置则默认 ZZ500、HS300
        index_cfg = getattr(self.config, 'index', None) or {}
        index_names = list(index_cfg.keys()) if index_cfg else ['ZZ500', 'HS300']
        for name in index_names:
            self.calc_index(name)
        self.calc_st()
        return

    def _calc_other_meta_etf(self):
        """ETF 模式：不写 industry.csv 依赖；ST 全 False；industry 矩阵占位（全 nan）。
        按 ALLEF/valid 逐日等权写入 index/*/weight.npy，供 SimpleDailyUniv / trader / hold 池与股票版接口一致。
        """
        n_d, n_t = len(self.dates), len(self.tickers)
        allef = os.path.join(self.config.upath, 'ALLEF')
        os.makedirs(allef, exist_ok=True)
        np.save(os.path.join(allef, 'st.npy'), np.zeros((n_d, n_t), dtype=bool))
        filedir = os.path.join(self.config.upath, self.folder_paths['industry'])
        os.makedirs(filedir, exist_ok=True)
        stub = np.full((n_d, n_t), np.nan, dtype=np.float32)
        np.save(os.path.join(filedir, 'industry.npy'), stub)
        np.save(os.path.join(filedir, 'trindustry.npy'), stub)

        valid_path = os.path.join(allef, 'valid.npy')
        valid = np.load(valid_path, allow_pickle=True)
        valid_f = np.asarray(valid, dtype=np.float64)
        row_sum = np.sum(valid_f, axis=-1, keepdims=True)
        eq_w = np.where(row_sum > 0, valid_f / row_sum * 100.0, 0.0).astype(np.float32)

        index_cfg = getattr(self.config, 'index', None) or {}
        index_names = list(index_cfg.keys()) if index_cfg else ['ZZ500', 'HS300']
        for name in index_names:
            idx_dir = os.path.join(self.config.upath, name)
            os.makedirs(idx_dir, exist_ok=True)
            np.save(os.path.join(idx_dir, 'weight.npy'), eq_w)

        self.logger.info(
            f'etf_mode: stub industry + st; equal-weight weight.npy for {index_names} '
            f'(dates={n_d}, tickers={n_t})'
        )
        return


    def calc_date_indices(self):
        """
        计算每个日期在本列表中相对的周、月、季度、年内的第几天（最小为0，遇到新周期重置为0）。
        Args:
            dates: 日期列表，格式为 [20200107, 20200108, ...]
        """
        dates = self.dates
        week_indices = []
        month_indices = []
        season_indices = []
        year_indices = []

        last_year = last_quarter = last_month = last_week = None
        week_counter = month_counter = season_counter = year_counter = 0

        for idx, date_int in enumerate(dates):
            date_str = str(date_int)
            year = int(date_str[:4])
            month = int(date_str[4:6])
            day = int(date_str[6:8])
            date_obj = date(year, month, day)
            # 周的唯一标识（年+周号）
            week_id = (date_obj.isocalendar()[0], date_obj.isocalendar()[1])
            # 季度
            quarter = (year, (month-1)//3+1)
            # 年
            if last_year != year:
                year_counter = 1
                last_year = year
            else:
                year_counter += 1
            year_indices.append(year_counter)
            # 季度
            if last_quarter != quarter:
                season_counter = 1
                last_quarter = quarter
            else:
                season_counter += 1
            season_indices.append(season_counter)
            # 月
            if last_month != (year, month):
                month_counter = 1
                last_month = (year, month)
            else:
                month_counter += 1
            month_indices.append(month_counter)
            # 周
            if last_week != week_id:
                week_counter = 1
                last_week = week_id
            else:
                week_counter += 1
            week_indices.append(week_counter)
       
        tickers_num = len(self.tickers)
        week_indices = np.tile(week_indices, (tickers_num, 1)).T
        filename = os.path.join(self.config.upath, 'BaseData', 'week_idx.npy')
        np.save(filename, np.array(week_indices, dtype = int))

        month_indices = np.tile(month_indices, (tickers_num, 1)).T
        filename = os.path.join(self.config.upath, 'BaseData', 'month_idx.npy')
        np.save(filename, np.array(month_indices, dtype = int))

        season_indices = np.tile(season_indices, (tickers_num, 1)).T
        filename = os.path.join(self.config.upath, 'BaseData', 'season_idx.npy')
        np.save(filename, np.array(season_indices, dtype = int))

        year_indices = np.tile(year_indices, (tickers_num, 1)).T
        filename = os.path.join(self.config.upath, 'BaseData', 'year_idx.npy')
        np.save(filename, np.array(year_indices, dtype = int))

        return


    def process(self, incremental=True):
        """
        执行完整的转换流程
        
        Args:
            incremental: 是否启用增量模式，默认True
        """
        # 确保输出目录存在
        if not os.path.exists(self.config.upath):
            os.makedirs(self.config.upath)
 
        self.load_tradingdays()
        self.calc_base_info(incremental=incremental)
        self.calc_market_fields(incremental=incremental)
        self.calc_valid()
        self.calc_returns()
        self.calc_volatility()
        self.calc_other_meta()
        self.calc_finance_fields(incremental=incremental)
        self.calc_date_indices()
        return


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
        logger = get_logger(f'./{args.log}')
        runner = Transformer(**config, logger = logger)
        runner.process()
