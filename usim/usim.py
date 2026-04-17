import os, sys
import argparse
import yaml
import dataclasses
from dataclasses import dataclass, field

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
sys.path.insert(0, ".")

from config.log_utils import get_logger

# 仅 transformer，downloader 已拆分为独立模块
try:
    from .transformer import Transformer
except ImportError:
    from usim.transformer import Transformer


@dataclass
class UsimConfig:
    """USIM 统一配置类"""
    # 基本配置
    raw_data_path: str  # 原始数据路径
    start_date: int  # 开始日期
    end_date: int  # 结束日期
    upath: str  # 输出路径
    
    # 执行控制
    run_downloader: bool = True  # 是否执行下载
    run_transformer: bool = True  # 是否执行转换
    
    # 增量模式控制
    incremental_download: bool = True  # 是否启用增量下载，默认True
    incremental_transform: bool = True  # 是否启用增量转化，默认True
    
    # Downloader 控制
    download_market: bool = True  # 是否下载市场数据
    download_daily_basic: bool = True  # 是否下载daily_basic数据
    download_finance: bool = True  # 是否下载财务数据
    download_industry: bool = True  # 是否下载行业数据
    download_index: bool = True  # 是否下载指数数据
    download_st_info: bool = True  # 是否下载ST信息
    
    # Transformer 控制
    transform_market: bool = True  # 是否转换市场数据
    transform_finance: bool = True  # 是否转换财务数据
    
    # Downloader 配置
    index: dict = field(default_factory=dict)  # 指数配置
    
    # Transformer 配置
    fields: dict = field(default_factory=dict)  # 市场字段映射
    finance_fields: dict = field(default_factory=dict)  # 财务字段映射
    # 滚动已实现波动率（见 transformer.calc_volatility）：windows、sources 等
    volatility: dict = field(default_factory=dict)
    # True：Transformer 使用 ETF 占位元数据（无行业/指数成分/ST 真实计算）
    etf_mode: bool = False


class UsimPipeline:
    """USIM 数据处理管道（仅 transformer，downloader 已拆分为独立模块）"""
    
    def __init__(self, config: UsimConfig, logger=None):
        if logger is None:
            self.logger = get_logger('./usim_pipeline.log')
        else:
            self.logger = logger
        self.config = config
        self.transformer = None
        if self.config.run_transformer:
            self._init_transformer()
    
    def _init_transformer(self):
        """初始化转换器"""
        transformer_config = {
            'base_data_path': self.config.raw_data_path,
            'upath': self.config.upath,
            'start_date': self.config.start_date,
            'end_date': self.config.end_date,
            'fields': self.config.fields,
            'finance_fields': self.config.finance_fields,
            'index': getattr(self.config, 'index', None) or {},
            'volatility': getattr(self.config, 'volatility', None) or {},
            'etf_mode': getattr(self.config, 'etf_mode', False),
            'logger': self.logger
        }
        self.transformer = Transformer(**transformer_config)
        self.logger.info('Transformer initialized')
    
    def run_transform(self):
        """执行转换流程"""
        if not self.config.run_transformer:
            self.logger.info('Skipping transform (run_transformer=False)')
            return
        
        if self.transformer is None:
            self._init_transformer()
        
        self.logger.info('=' * 50)
        self.logger.info('Starting transform process')
        self.logger.info('=' * 50)
        
        # 确保输出目录存在
        if not os.path.exists(self.config.upath):
            os.makedirs(self.config.upath)
        
        # 加载交易日信息（必需）
        self.transformer.load_tradingdays()
        
        # 计算基础信息（必需）
        self.logger.info(f'Calculating base info... (incremental={self.config.incremental_transform})')
        self.transformer.calc_base_info(incremental=self.config.incremental_transform)
        
        # 根据配置转换各类数据
        if self.config.transform_market:
            self.logger.info(f'Transforming market data... (incremental={self.config.incremental_transform})')
            self.transformer.calc_market_fields(incremental=self.config.incremental_transform)
        else:
            self.logger.info('Skipping market data transformation')
        
        # 计算有效性和收益（通常需要市场数据）
        if self.config.transform_market:
            self.logger.info('Calculating validity and returns...')
            self.transformer.calc_valid()
            self.transformer.calc_returns()
            self.transformer.calc_volatility() 
        # 计算其他元数据（行业、指数、ST等）
        self.logger.info('Calculating other metadata...')
        self.transformer.calc_other_meta()
        
        if self.config.transform_finance:
            self.logger.info(f'Transforming financial data... (incremental={self.config.incremental_transform})')
            self.transformer.calc_finance_fields(incremental=self.config.incremental_transform)
        else:
            self.logger.info('Skipping financial data transformation')
        
        # 计算日期索引
        self.logger.info('Calculating date indices...')
        self.transformer.calc_date_indices()
        
        self.logger.info('=' * 50)
        self.logger.info('Transform process completed')
        self.logger.info('=' * 50)
    
    def run(self):
        """执行转换流程（仅 transformer）"""
        self.logger.info('=' * 70)
        self.logger.info('USIM Pipeline Started (transformer only)')
        self.logger.info('=' * 70)
        self.logger.info(f'Start Date: {self.config.start_date}')
        self.logger.info(f'End Date: {self.config.end_date}')
        self.logger.info(f'Raw Data Path: {self.config.raw_data_path}')
        self.logger.info(f'Output Path: {self.config.upath}')
        self.logger.info('=' * 70)
        if self.config.run_transformer:
            self.run_transform()
        self.logger.info('=' * 70)
        self.logger.info('USIM Pipeline Completed')
        self.logger.info('=' * 70)


def load_config_from_yaml(yaml_path: str) -> UsimConfig:
    """
    从 YAML 文件加载配置
    
    Args:
        yaml_path: YAML 配置文件路径
        
    Returns:
        UsimConfig 配置对象
    """
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.load(f, Loader=yaml.FullLoader)
    
    # 提取 downloader 和 transformer 的配置
    downloader_config = config_dict.get('downloader', {})
    transformer_config = config_dict.get('transformer', {})
    
    # 构建统一的配置对象
    # 优先使用顶层配置，其次使用子配置，最后使用默认值
    usim_config = UsimConfig(
        raw_data_path=config_dict.get('raw_data_path', './run_dir/offline/raw_data'),
        start_date=config_dict.get('start_date', 20100101),
        end_date=config_dict.get('end_date', 20250101),
        upath=config_dict.get('upath', './run_dir/offline/usim/'),
        
        # 执行控制
        run_downloader=config_dict.get('run_downloader', True),
        run_transformer=config_dict.get('run_transformer', True),
        
        # 增量模式控制
        incremental_download=config_dict.get('incremental_download', True),
        incremental_transform=config_dict.get('incremental_transform', True),
        
        # Downloader 控制
        download_market=config_dict.get('download_market', True),
        download_daily_basic=config_dict.get('download_daily_basic', True),
        download_finance=config_dict.get('download_finance', True),
        download_industry=config_dict.get('download_industry', True),
        download_index=config_dict.get('download_index', True),
        download_st_info=config_dict.get('download_st_info', True),
        
        # Transformer 控制
        transform_market=config_dict.get('transform_market', True),
        transform_finance=config_dict.get('transform_finance', True),
        
        # 其他配置
        index=config_dict.get('index', downloader_config.get('index', {})),
        fields=transformer_config.get('fields', {}),
        finance_fields=transformer_config.get('finance_fields', {}),
        volatility=(
            config_dict.get('volatility')
            if config_dict.get('volatility') is not None
            else transformer_config.get('volatility', {})
        )
        or {},
        etf_mode=bool(config_dict.get('etf_mode', False)),
    )
    
    return usim_config


def cmd_parser():
    """命令行参数解析"""
    parser = argparse.ArgumentParser(description='USIM Data Pipeline')
    parser.add_argument('-c', '--config', type=str, required=True, help='YAML configuration file path')
    parser.add_argument('-l', '--log', type=str, required=False, default='./logs/usim_pipeline.log', help='Log file path')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = cmd_parser()
    
    # 加载配置
    config = load_config_from_yaml(args.config)
    
    # 创建日志记录器
    logger = get_logger(args.log)
    
    # 创建并运行管道
    pipeline = UsimPipeline(config, logger=logger)
    pipeline.run()
