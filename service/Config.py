"""
Config.py - 配置管理模块

支持从 YAML 配置文件读取参数，包括：
- 资金规模
- 时间窗口配置
- VWAP 阈值参数
- 富途 API 配置
- 文件路径配置
"""

import os
import sys
import yaml
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from datetime import time, datetime, timedelta
import numpy as np

# 尝试导入项目内的pearson模块
try:
    # 添加项目根目录到路径（如果pearson在项目根目录）
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    from pearson.utils.UsimUniverse import UsimTradingDays
    PEARSON_AVAILABLE = True
except ImportError:
    PEARSON_AVAILABLE = False
    import warnings
    warnings.warn("pearson module not available, cannot auto-calculate previous trading day")


@dataclass
class AccountConfig:
    """账户配置"""
    name: str  # 账户名称
    total_capital: float  # 总资金（仅用于replay模式）
    position_percentage: float = 1.0  # 仓位百分比（0.0-1.0），用于控制实际使用的资金比例，例如0.8表示使用80%的资金
    futu_host: str = "127.0.0.1"
    futu_port: int = 11111
    futu_market: str = "CN"  # CN/HK/US
    futu_trd_env: str = "SIMULATE"  # SIMULATE/REAL
    futu_unlock_password: Optional[str] = None  # 实盘交易密码
    
    # 风险控制参数（账户级）
    max_position_per_stock: float = 0.2  # 单只股票最大持仓比例（总资金的20%）
    max_daily_trades: int = 50  # 单日最大交易次数
    max_daily_loss: float = 0.05  # 单日最大亏损比例（总资金的5%）
    min_trade_interval_seconds: int = 30  # 最小交易间隔（秒）
    max_drawdown: float = 0.1  # 最大回撤比例（总资金的10%）

@dataclass
class TradingConfig:
    """交易配置"""
    # 全局配置
    total_capital: float = 1000000.0  # 总资金（默认值，多账户配置时使用账户特定的资金，仅用于replay模式）
    position_percentage: float = 1.0  # 仓位百分比（0.0-1.0），用于控制实际使用的资金比例，例如0.8表示使用80%的资金
    futu_market: str = "CN"  # 市场类型（CN/HK/US，默认值，多账户配置时使用账户特定的市场）
    futu_host: str = "127.0.0.1"  # 富途OpenD服务地址（默认值）
    futu_port: int = 11111  # 富途OpenD服务端口（默认值）
    futu_trd_env: str = "SIMULATE"  # 交易环境（SIMULATE/REAL，默认值）
    futu_unlock_password: Optional[str] = None  # 实盘交易密码（默认值）
    start_time: str = "09:30"  # 交易开始时间（实际交易从9:45开始，9:30-9:45是hold时间）
    end_time: str = "15:00"  # 交易结束时间（实际交易到14:45结束，14:45-15:00是hold时间）
    num_windows: int = 8  # 时间窗口数量（共8个窗口）
    force_buy_before_minutes: int = 5  # 窗口结束前N分钟强制买入
    
    # 交易价格策略配置
    trade_price: str = "vwap"  # 交易价格策略：vwap（VWAP策略）或 open（开盘策略）
    
    # VWAP 策略参数
    vwap_threshold: float = 1.001  # VWAP阈值：Price <= VWAP * threshold 时立即买入
    vwap_price_limit: float = 1.005  # 挂单价格上限：min(卖一价, VWAP * vwap_price_limit)
    check_interval_minutes: int = 10  # 价格偏高时重新检查的间隔（分钟）
    
    # 订单参数
    lot_size: int = 100  # 最小交易单位（A股为100股）
    order_timeout_seconds: int = 60  # 订单超时时间（秒），超过此时间未成交则撤单重发
    
    # 风险控制参数（默认值，多账户配置时使用账户特定的参数）
    max_position_per_stock: float = 0.2  # 单只股票最大持仓比例（总资金的20%）
    max_daily_trades: int = 50  # 单日最大交易次数
    max_daily_loss: float = 0.05  # 单日最大亏损比例（总资金的5%）
    min_trade_interval_seconds: int = 30  # 最小交易间隔（秒）
    max_drawdown: float = 0.1  # 最大回撤比例（总资金的10%）
    
    # 文件路径
    data_dir: Optional[str] = None  # 数据根目录，如果配置了此目录，会自动推导udata_path、hold_file_base_dir和trade_log_dir
    hold_file_base_dir: Optional[str] = None  # hold文件基础目录，如果为None且data_dir已配置，则从data_dir推导
    trade_log_dir: Optional[str] = None  # 交易日志目录，如果为None且data_dir已配置，则从data_dir推导为data_dir/date/trade_logs/
    pearson_udata_path: Optional[str] = None  # pearson universe数据路径（用于计算上一个交易日），如果为None则尝试自动查找或从data_dir推导
    
    # 多账户配置
    accounts: List[AccountConfig] = field(default_factory=list)
    default_account: Optional[str] = None
    
    def __post_init__(self):
        """后处理：转换时间字符串为time对象并验证配置"""
        # 验证配置参数
        self._validate_config()
        
        # 转换时间字符串为time对象（如果配置了）
        if self.start_time:
            self.start_time_obj = self._parse_time(self.start_time)
        else:
            self.start_time_obj = None
        
        if self.end_time:
            self.end_time_obj = self._parse_time(self.end_time)
        else:
            self.end_time_obj = None
        
        # 计算每个窗口的时长（分钟）（仅当配置了时间窗口时）
        if self.start_time_obj and self.end_time_obj and self.num_windows > 0:
            start_minutes = self.start_time_obj.hour * 60 + self.start_time_obj.minute
            end_minutes = self.end_time_obj.hour * 60 + self.end_time_obj.minute
            total_minutes = end_minutes - start_minutes
            self.window_duration_minutes = total_minutes / self.num_windows
        else:
            self.window_duration_minutes = None
        
        # 验证多账户配置
        self._validate_accounts()
    
    def _validate_config(self):
        """验证配置参数的有效性"""
        # 验证仓位百分比
        if not 0 < self.position_percentage <= 1.0:
            raise ValueError(f"position_percentage must be between 0 and 1, got {self.position_percentage}")
        
        # 验证交易价格策略
        if self.trade_price not in ["vwap", "open"]:
            raise ValueError(f"trade_price must be 'vwap' or 'open', got {self.trade_price}")
        
        # VWAP策略需要时间窗口配置
        if self.trade_price == "vwap":
            # 验证时间配置
            if not self.start_time or not self.end_time:
                raise ValueError("start_time and end_time must be specified for VWAP strategy")
            
            # 验证窗口数量
            if self.num_windows <= 0:
                raise ValueError(f"num_windows must be positive, got {self.num_windows}")
            
            # 验证强制买入时间
            if self.force_buy_before_minutes < 0:
                raise ValueError(f"force_buy_before_minutes must be non-negative, got {self.force_buy_before_minutes}")
            
            # 验证VWAP参数
            if self.vwap_threshold <= 0:
                raise ValueError(f"vwap_threshold must be positive, got {self.vwap_threshold}")
            
            if self.vwap_price_limit <= 0:
                raise ValueError(f"vwap_price_limit must be positive, got {self.vwap_price_limit}")
            
            if self.check_interval_minutes <= 0:
                raise ValueError(f"check_interval_minutes must be positive, got {self.check_interval_minutes}")
        
        # Open策略不需要时间窗口配置，但如果配置了也不会报错（向后兼容）
        
        # 验证订单参数
        if self.lot_size <= 0:
            raise ValueError(f"lot_size must be positive, got {self.lot_size}")
        
        if self.order_timeout_seconds <= 0:
            raise ValueError(f"order_timeout_seconds must be positive, got {self.order_timeout_seconds}")
    
    def _validate_accounts(self):
        """验证多账户配置"""
        # 验证每个账户
        for account in self.accounts:
            # 验证账户名称
            if not account.name:
                raise ValueError("Account name cannot be empty")
            
            # 验证资金规模
            if account.total_capital <= 0:
                raise ValueError(f"total_capital must be positive for account {account.name}, got {account.total_capital}")
            if not 0 < account.position_percentage <= 1.0:
                raise ValueError(f"position_percentage must be between 0 and 1 for account {account.name}, got {account.position_percentage}")
            
            # 验证富途API配置
            if account.futu_market not in ["CN", "HK", "US"]:
                raise ValueError(f"futu_market must be CN, HK, or US for account {account.name}, got {account.futu_market}")
            
            if account.futu_trd_env not in ["SIMULATE", "REAL"]:
                raise ValueError(f"futu_trd_env must be SIMULATE or REAL for account {account.name}, got {account.futu_trd_env}")
            
            # 验证实盘交易密码
            if account.futu_trd_env == "REAL" and not account.futu_unlock_password:
                raise ValueError(f"futu_unlock_password is required for REAL trading environment for account {account.name}")
            
            # 验证风险控制参数
            if not 0 < account.max_position_per_stock <= 1:
                raise ValueError(f"max_position_per_stock must be between 0 and 1 for account {account.name}, got {account.max_position_per_stock}")
            
            if account.max_daily_trades <= 0:
                raise ValueError(f"max_daily_trades must be positive for account {account.name}, got {account.max_daily_trades}")
            
            if not 0 < account.max_daily_loss <= 1:
                raise ValueError(f"max_daily_loss must be between 0 and 1 for account {account.name}, got {account.max_daily_loss}")
            
            if account.min_trade_interval_seconds < 0:
                raise ValueError(f"min_trade_interval_seconds must be non-negative for account {account.name}, got {account.min_trade_interval_seconds}")
            
            if not 0 < account.max_drawdown <= 1:
                raise ValueError(f"max_drawdown must be between 0 and 1 for account {account.name}, got {account.max_drawdown}")
        
        # 验证默认账户
        if self.default_account:
            account_names = [acc.name for acc in self.accounts]
            if self.default_account not in account_names:
                raise ValueError(f"Default account {self.default_account} not found in accounts list")
        
        # 如果没有指定默认账户且只有一个账户，使用该账户作为默认
        elif len(self.accounts) == 1:
            self.default_account = self.accounts[0].name
    
    @staticmethod
    def _parse_time(time_str: str) -> time:
        """解析时间字符串为time对象"""
        hour, minute = map(int, time_str.split(":"))
        return time(hour, minute)
    
    def get_window_times(self) -> list:
        """
        获取所有时间窗口的起止时间
        
        对于VWAP策略：返回配置的时间窗口
        对于Open策略：返回空列表（Open策略不使用时间窗口）
        
        Returns:
            list: [(start_time, end_time), ...] 每个元素为 (time对象, time对象)
        """
        # Open策略不使用时间窗口
        if self.trade_price == "open":
            return []
        
        # VWAP策略：如果配置了时间窗口，使用配置；否则使用默认值
        if not self.start_time_obj or not self.end_time_obj or self.num_windows <= 0:
            # 如果没有配置时间窗口，返回空列表
            return []
        
        windows = []
        start_minutes = self.start_time_obj.hour * 60 + self.start_time_obj.minute
        end_minutes = self.end_time_obj.hour * 60 + self.end_time_obj.minute
        total_minutes = end_minutes - start_minutes
        window_duration_minutes = total_minutes / self.num_windows
        
        # 根据配置生成窗口
        for i in range(self.num_windows):
            window_start_minutes = start_minutes + i * window_duration_minutes
            window_end_minutes = start_minutes + (i + 1) * window_duration_minutes
            
            # 最后一个窗口结束时间应该是end_time
            if i == self.num_windows - 1:
                window_end_minutes = end_minutes
            
            window_start_hour = int(window_start_minutes // 60)
            window_start_minute = int(window_start_minutes % 60)
            window_end_hour = int(window_end_minutes // 60)
            window_end_minute = int(window_end_minutes % 60)
            
            windows.append((time(window_start_hour, window_start_minute), 
                          time(window_end_hour, window_end_minute)))
        
        return windows


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置
        
        Args:
            config_path: YAML配置文件路径，如果为None则使用默认配置
        """
        self.config_path = config_path
        self.trading_config = TradingConfig()
        
        if config_path and os.path.exists(config_path):
            self.load_from_yaml(config_path)
    
    def load_from_yaml(self, config_path: str):
        """
        从YAML文件加载配置
        
        Args:
            config_path: YAML配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        if config_dict is None:
            return
        
        # 支持新的配置结构：common、strategy、vwap、open sections
        # 同时保持向后兼容性：如果存在旧的 trading section，仍然支持
        
        # 1. 加载公共配置（common section）
        if 'common' in config_dict:
            common_dict = config_dict['common']
            # 公共配置字段映射
            common_fields = [
                'total_capital', 'position_percentage',
                'lot_size', 'order_timeout_seconds',
                'max_position_per_stock', 'max_daily_trades',
                'min_trade_interval_seconds',
                'trade_price',  # 策略选择
                'data_dir'  # 文件路径配置
            ]
            for key in common_fields:
                if key in common_dict and hasattr(self.trading_config, key):
                    setattr(self.trading_config, key, common_dict[key])
        
        # 2. 加载VWAP策略配置（vwap section）
        if 'vwap' in config_dict:
            vwap_dict = config_dict['vwap']
            # VWAP策略字段映射：配置文件中使用简短名称，映射到TradingConfig的完整字段名
            vwap_field_mapping = {
                'threshold': 'vwap_threshold',
                'price_limit': 'vwap_price_limit',
                'check_interval_minutes': 'check_interval_minutes',
                # 时间窗口配置（VWAP策略特有）
                'start_time': 'start_time',
                'end_time': 'end_time',
                'num_windows': 'num_windows',
                'force_buy_before_minutes': 'force_buy_before_minutes'
            }
            for config_key, field_name in vwap_field_mapping.items():
                if config_key in vwap_dict and hasattr(self.trading_config, field_name):
                    setattr(self.trading_config, field_name, vwap_dict[config_key])
        
        # 4. 加载Open策略配置（open section）
        # 目前Open策略没有特殊配置，但预留空间
        if 'open' in config_dict:
            open_dict = config_dict['open']
            # 未来可以在这里添加Open策略特定配置
            # 例如：auction_start_time, auction_end_time等
            pass
        
        # 向后兼容：如果存在旧的 trading section，仍然支持
        if 'trading' in config_dict:
            trading_dict = config_dict['trading']
            for key, value in trading_dict.items():
                if hasattr(self.trading_config, key):
                    # 如果新结构已经设置了该值，旧配置不会覆盖（新结构优先）
                    current_value = getattr(self.trading_config, key, None)
                    if current_value is None or current_value == getattr(TradingConfig(), key, None):
                        setattr(self.trading_config, key, value)
        
        # 更新文件路径
        if 'paths' in config_dict:
            paths_dict = config_dict['paths']
            for key, value in paths_dict.items():
                if hasattr(self.trading_config, key):
                    setattr(self.trading_config, key, value)
        
        # 更新data_dir配置（如果配置了data_dir，可以自动推导其他路径）
        # 注意：如果common section中已经设置了data_dir，这里不会覆盖（common优先）
        if 'data_dir' in config_dict and self.trading_config.data_dir is None:
            self.trading_config.data_dir = config_dict['data_dir']
        
        # 更新pearson配置
        if 'pearson' in config_dict:
            pearson_dict = config_dict['pearson']
            if 'udata_path' in pearson_dict:
                udata_path_value = pearson_dict['udata_path']
                # 如果配置为null，保持为None
                if udata_path_value is not None:
                    self.trading_config.pearson_udata_path = udata_path_value
        
        # 更新富途API配置（从futu段映射到trading_config）
        if 'futu' in config_dict:
            futu_dict = config_dict['futu']
            # 映射futu配置到trading_config
            futu_mapping = {
                'market': 'futu_market',
                'host': 'futu_host',
                'port': 'futu_port',
                'trd_env': 'futu_trd_env',
                'unlock_password': 'futu_unlock_password',
            }
            for futu_key, trading_key in futu_mapping.items():
                if futu_key in futu_dict and hasattr(self.trading_config, trading_key):
                    setattr(self.trading_config, trading_key, futu_dict[futu_key])
        
        # 加载多账户配置
        if 'accounts' in config_dict:
            accounts_list = config_dict['accounts']
            self.trading_config.accounts = []
            for account_dict in accounts_list:
                account = AccountConfig(**account_dict)
                self.trading_config.accounts.append(account)
        
        # 更新默认账户
        if 'default_account' in config_dict:
            self.trading_config.default_account = config_dict['default_account']
        
        # 重新执行后处理和验证
        self.trading_config.__post_init__()
    
    def _find_latest_usim_dir(self) -> Optional[Tuple[str, str]]:
        """
        从data_dir下找到最新的包含usim/dates.npy的目录
        
        Returns:
            Optional[Tuple[str, str]]: (date_str, udata_path) 如果找到，否则None
        """
        if not self.trading_config.data_dir or not os.path.exists(self.trading_config.data_dir):
            return None
        
        # 扫描data_dir下的所有日期目录
        latest_date = None
        latest_path = None
        
        try:
            for item in os.listdir(self.trading_config.data_dir):
                item_path = os.path.join(self.trading_config.data_dir, item)
                if not os.path.isdir(item_path):
                    continue
                
                # 检查是否是日期格式（YYYYMMDD）
                if len(item) == 8 and item.isdigit():
                    usim_path = os.path.join(item_path, "usim")
                    dates_file = os.path.join(usim_path, "dates.npy")
                    
                    if os.path.exists(dates_file):
                        # 找到包含dates.npy的目录，比较日期
                        if latest_date is None or item > latest_date:
                            latest_date = item
                            latest_path = usim_path
            
            if latest_date and latest_path:
                return (latest_date, latest_path)
        except Exception as e:
            # Config类没有logger，使用logging模块
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to scan data_dir for usim directories: {e}")
        
        return None
    
    def _get_udata_path(self, date: Optional[str] = None) -> Optional[str]:
        """
        获取udata_path，支持从data_dir自动推导
        
        Args:
            date: 日期（YYYYMMDD格式），用于从data_dir推导路径
            
        Returns:
            Optional[str]: udata_path，如果无法确定则返回None
        """
        # 如果配置了pearson_udata_path，直接使用
        if self.trading_config.pearson_udata_path:
            return self.trading_config.pearson_udata_path
        
        # 如果配置了data_dir，从data_dir推导
        if self.trading_config.data_dir:
            if date:
                # 使用指定日期推导：data_dir/YYYYMMDD/usim
                return os.path.join(self.trading_config.data_dir, str(date), "usim")
            else:
                # 如果没有指定日期，尝试找到最新的usim目录
                latest_info = self._find_latest_usim_dir()
                if latest_info:
                    return latest_info[1]  # 返回udata_path
                # 如果找不到，尝试使用当前日期
                current_date = datetime.now().strftime("%Y%m%d")
                return os.path.join(self.trading_config.data_dir, current_date, "usim")
        
        # 尝试从环境变量获取
        udata_path = os.environ.get('UDATA_PATH')
        if udata_path:
            return udata_path
        
        # 尝试使用默认路径（相对于项目根目录）
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        possible_paths = [
            os.path.join(project_root, 'stock_data', 'usim'),
            os.path.join(project_root, 'usim'),
            os.path.join(project_root, 'data', 'usim'),
        ]
        for path in possible_paths:
            dates_file = os.path.join(path, 'dates.npy')
            if os.path.exists(dates_file):
                return path
        
        return None
    
    def get_previous_trading_day(self, date: Optional[str] = None, udata_path: Optional[str] = None) -> str:
        """
        获取上一个交易日
        
        Args:
            date: 当前日期（YYYYMMDD格式），如果为None则使用今天
            udata_path: pearson universe数据路径（包含dates.npy文件），如果为None则尝试从配置获取
            
        Returns:
            str: 上一个交易日的日期字符串（YYYYMMDD格式）
        """
        if not PEARSON_AVAILABLE:
            raise ImportError(
                "pearson module is required to calculate previous trading day. "
                "Please ensure pearson directory is in the project."
            )
        
        # 转换日期为整数格式（pearson使用整数日期）
        if date is None:
            current_date_int = int(datetime.now().strftime("%Y%m%d"))
        else:
            current_date_int = int(str(date))
        
        # 如果没有提供udata_path，尝试自动获取
        if udata_path is None:
            # 首先尝试找到最新的usim目录（不依赖日期）
            latest_info = self._find_latest_usim_dir()
            if latest_info:
                udata_path = latest_info[1]  # 使用找到的最新usim路径
                import logging
                logger = logging.getLogger(__name__)
                logger.info(f"Found latest usim directory: {udata_path} (date: {latest_info[0]})")
            else:
                # 如果找不到，尝试使用当前日期从data_dir推导
                udata_path = self._get_udata_path(date=str(current_date_int))
                # 如果找不到，尝试不使用日期推导（可能是全局路径）
                if not udata_path or not os.path.exists(udata_path):
                    udata_path = self._get_udata_path(date=None)
        
        if not udata_path:
            raise ValueError(
                "udata_path is required to calculate previous trading day. "
                "Please configure 'data_dir' or 'pearson.udata_path' in service.yaml, "
                "or set UDATA_PATH environment variable."
            )
        
        if not os.path.exists(udata_path):
            raise ValueError(f"udata_path does not exist: {udata_path}")
        
        dates_file = os.path.join(udata_path, 'dates.npy')
        if not os.path.exists(dates_file):
            raise ValueError(f"dates.npy not found in {udata_path}")
        
        # 使用UsimTradingDays加载交易日历
        try:
            trading_days_obj = UsimTradingDays(udata_path, name='univequity')
            trading_days_obj.load()
            trading_days = trading_days_obj.days  # numpy array of integers
            
            # 找到当前日期之前的最后一个交易日
            # trading_days是整数数组（YYYYMMDD格式）
            previous_trading_days = trading_days[trading_days < current_date_int]
            
            if len(previous_trading_days) == 0:
                raise ValueError(f"No previous trading day found before {current_date_int}")
            
            previous_trading_day_int = previous_trading_days[-1]  # 最后一个（最大的）
            return str(previous_trading_day_int)
            
        except Exception as e:
            raise ValueError(f"Failed to get previous trading day using pearson: {e}")
    
    def get_hold_file_path(self, date: Optional[str] = None, use_previous_trading_day: bool = True, udata_path: Optional[str] = None) -> str:
        """
        获取hold文件路径
        
        Args:
            date: 日期字符串，格式 YYYYMMDD（可以是字符串或整数）
                 如果use_previous_trading_day=True，会基于此日期计算上一个交易日作为hold文件日期
                 如果为None且use_previous_trading_day=True，则基于今天计算上一个交易日
            use_previous_trading_day: 如果为True，始终使用上一个交易日作为hold文件日期（即使传入了date）
            udata_path: pearson universe数据路径（用于计算上一个交易日）
            
        Returns:
            str: hold文件完整路径
        """
        # 如果需要使用上一个交易日
        if use_previous_trading_day:
            try:
                # 基于传入的date（或今天）计算上一个交易日
                base_date = date if date else None
                hold_file_date = self.get_previous_trading_day(date=base_date, udata_path=udata_path)
                date = hold_file_date
            except ImportError:
                raise ImportError(
                    "pearson module is required for auto-calculating previous trading day. "
                    "Please ensure pearson directory is in the project."
                )
            except Exception as e:
                raise ValueError(f"Failed to calculate previous trading day: {e}")
        
        # 如果date仍然为None，使用今天（这种情况不应该发生，因为use_previous_trading_day=True时会计算）
        if date is None:
            date = datetime.now().strftime("%Y%m%d")
        
        # 确保date是字符串类型
        date_str = str(date)
        
        # 确定hold_file_base_dir
        hold_file_base_dir = self.trading_config.hold_file_base_dir
        if not hold_file_base_dir:
            # 如果未配置hold_file_base_dir，尝试从data_dir推导
            if self.trading_config.data_dir:
                # 从data_dir推导：data_dir/YYYYMMDD/sig2hold
                hold_file_base_dir = os.path.join(self.trading_config.data_dir, date_str, "sig2hold")
            else:
                raise ValueError(
                    "hold_file_base_dir is not configured. "
                    "Please configure 'data_dir' or 'paths.hold_file_base_dir' in service.yaml."
                )
        else:
            # 如果配置了hold_file_base_dir，使用它并拼接日期和sig2hold
            hold_file_base_dir = os.path.join(hold_file_base_dir, date_str, "sig2hold")
        
        return os.path.join(hold_file_base_dir, "hold_top.csv")
    
    def get_trade_log_path(self, date: str) -> str:
        """
        获取指定日期的交易日志文件路径
        
        Args:
            date: 日期字符串，格式 YYYYMMDD（可以是字符串或整数）
            
        Returns:
            str: 交易日志文件完整路径
        """
        # 确保date是字符串类型
        date_str = str(date)
        
        # 确定trade_log_dir
        trade_log_dir = self.trading_config.trade_log_dir
        if not trade_log_dir:
            # 如果未配置trade_log_dir，尝试从data_dir推导
            if self.trading_config.data_dir:
                # 从data_dir推导：data_dir/YYYYMMDD/trade_logs
                trade_log_dir = os.path.join(self.trading_config.data_dir, date_str, "trade_logs")
            else:
                raise ValueError(
                    "trade_log_dir is not configured. "
                    "Please configure 'data_dir' or 'paths.trade_log_dir' in service.yaml."
                )
        
        os.makedirs(trade_log_dir, exist_ok=True)
        return os.path.join(
            trade_log_dir,
            f"trade_log_{date_str}.csv"
        )
