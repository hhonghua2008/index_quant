"""
FutuClient.py - 富途客户端封装

封装富途 API 的核心功能：
- 登录连接
- 获取 cur_kline（用于计算 VWAP）
- place_order（下单）
"""

import logging
from typing import Optional, Dict
import pandas as pd

from .FutuWrapper import FutuWrapper, MarketType, TrdSide, OrderType, TrdEnv


class FutuClient:
    """
    富途客户端封装类
    
    简化 FutuWrapper 的接口，专注于核心交易功能
    """
    
    def __init__(
        self,
        market: str = "CN",
        host: str = "127.0.0.1",
        port: int = 11111,
        trd_env: str = "SIMULATE",
        unlock_password: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化 FutuClient
        
        Args:
            market: 市场类型（CN/HK/US）
            host: OpenD 服务地址
            port: OpenD 服务端口
            trd_env: 交易环境（SIMULATE/REAL）
            unlock_password: 交易密码（实盘交易需要）
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        
        # 转换市场类型
        market_map = {
            "CN": MarketType.CN,
            "HK": MarketType.HK,
            "US": MarketType.US,
        }
        market_type = market_map.get(market.upper(), MarketType.CN)
        
        # 转换交易环境
        trd_env_map = {
            "SIMULATE": TrdEnv.SIMULATE,
            "REAL": TrdEnv.REAL,
        }
        trd_env_enum = trd_env_map.get(trd_env.upper(), TrdEnv.SIMULATE)
        
        # 创建 FutuWrapper 实例
        self.wrapper = FutuWrapper(
            market=market_type,
            host=host,
            port=port,
            trd_env=trd_env_enum,
            unlock_password=unlock_password,
            logger=self.logger,
        )
    
    def login(self, quote_only: bool = False) -> bool:
        """
        登录/连接到富途 OpenD 服务
        
        Args:
            quote_only: 如果为True，只连接行情上下文（用于获取K线数据等），不连接交易上下文
        
        Returns:
            bool: 连接是否成功
        """
        return self.wrapper.connect(quote_only=quote_only)
    
    def logout(self):
        """登出/断开连接"""
        self.wrapper.disconnect()
    
    def get_cur_kline(
        self, code: str, ktype: str = "K_1M", count: int = 240
    ) -> Optional[pd.DataFrame]:
        """
        获取当前 K 线数据（用于计算 VWAP）
        
        Args:
            code: 股票代码
            ktype: K 线类型（K_1M, K_5M, K_DAY 等）
            count: 获取的 K 线数量
            
        Returns:
            pd.DataFrame: K 线数据，如果失败返回 None
        """
        return self.wrapper.get_cur_kline(code, ktype=ktype, count=count)
    
    def get_market_snapshot(self, codes: list) -> Dict[str, Dict]:
        """
        获取市场快照数据（获取实时价格）
        
        Args:
            codes: 股票代码列表
            
        Returns:
            Dict[str, Dict]: {code: snapshot_data}
        """
        return self.wrapper.get_market_snapshot(codes)
    
    def get_order_book(self, code: str) -> Optional[Dict]:
        """
        获取订单簿数据（获取卖一价）
        
        Args:
            code: 股票代码
            
        Returns:
            Dict: 订单簿数据，包含 ask_price（卖一价）
        """
        return self.wrapper.get_order_book(code)
    
    def calculate_vwap(self, code: str) -> Optional[float]:
        """
        计算实时 VWAP
        
        Args:
            code: 股票代码
            
        Returns:
            float: VWAP值，如果计算失败返回 None
        """
        vwap_data = self.wrapper.calculate_realtime_vwap(code)
        if vwap_data:
            return vwap_data.vwap
        return None
    
    def place_order(
        self,
        code: str,
        price: float,
        qty: int,
        side: str = "BUY",
    ) -> Optional[str]:
        """
        下单
        
        Args:
            code: 股票代码
            price: 委托价格
            qty: 委托数量
            side: 买卖方向（BUY/SELL）
            
        Returns:
            str: 订单ID，如果下单失败返回 None
        """
        # 转换买卖方向
        side_map = {
            "BUY": TrdSide.BUY,
            "SELL": TrdSide.SELL,
        }
        side_enum = side_map.get(side.upper(), TrdSide.BUY)
        
        return self.wrapper.place_order(
            code=code,
            price=price,
            qty=qty,
            side=side_enum,
            order_type=OrderType.NORMAL,
        )
    
    def get_current_price(self, code: str) -> Optional[float]:
        """
        获取当前价格
        
        Args:
            code: 股票代码
            
        Returns:
            float: 当前价格，如果获取失败返回 None
        """
        try:
            snapshot = self.wrapper.get_market_snapshot([code])
            # 注意：snapshot中的key是格式化后的代码（如 "SH.605258"），不是原始代码
            # 需要检查格式化后的代码
            formatted_code = self.wrapper._format_code(code)
            if formatted_code in snapshot:
                price = snapshot[formatted_code].get("last_price")
                if price and price > 0:
                    return float(price)
            # 如果格式化后的代码不在snapshot中，尝试原始代码
            if code in snapshot:
                price = snapshot[code].get("last_price")
                if price and price > 0:
                    return float(price)
            self.logger.debug(f"Price not found in snapshot for {code} (formatted: {formatted_code})")
            return None
        except Exception as e:
            self.logger.warning(f"Error getting price for {code}: {e}")
            return None
    
    def get_ask_price(self, code: str) -> Optional[float]:
        """
        获取卖一价
        
        Args:
            code: 股票代码
            
        Returns:
            float: 卖一价，如果获取失败返回 None
        """
        order_book = self.get_order_book(code)
        if order_book:
            return order_book.get("ask_price")
        return None
    
    def get_bid_price(self, code: str) -> Optional[float]:
        """
        获取买一价
        
        Args:
            code: 股票代码
            
        Returns:
            float: 买一价，如果获取失败返回 None
        """
        order_book = self.get_order_book(code)
        if order_book:
            return order_book.get("bid_price")
        return None
    
    def get_available_capital(self) -> Optional[float]:
        """
        获取可用资金
        
        Returns:
            float: 可用资金，如果获取失败返回 None
        """
        account_info = self.wrapper.get_account_info()
        if account_info:
            power = account_info.get("power", 0.0)
            self.logger.debug(
                f"Available capital from API: power={power:,.2f}, "
                f"total_assets={account_info.get('total_assets', 0.0):,.2f}, "
                f"cash={account_info.get('cash', 0.0):,.2f}"
            )
            return power
        self.logger.warning("Failed to get account info, returning None")
        return None
    
    def __enter__(self):
        """上下文管理器入口"""
        self.login()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.logout()
