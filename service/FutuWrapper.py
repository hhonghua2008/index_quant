"""
FutuWrapper.py - 富途 API 封装模块

封装富途的下单、撤单、查持仓、查分时快照功能
重点实现：
1. VWAP 偏离度计算：从富途 API 获取当前分时线，计算成交额/成交量得到实时 VWAP
2. 订单管理：被动挂单逻辑，以 Bid1 价格挂限价单，30秒未成交则撤单重挂
"""

import time
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import pandas as pd

try:
    from futu import (
        OpenUSTradeContext,
        OpenHKTradeContext,
        OpenSecTradeContext,
        TrdMarket,
        TrdSide,
        OrderType,
        OrderStatus,
        TrdEnv,
        ModifyOrderOp,
        RET_OK,
        RET_ERROR,
        SubType,
    )
    from futu import OpenQuoteContext
except ImportError:
    raise ImportError(
        "futu-api package not installed. Please install it with: pip install futu-api"
    )


class MarketType(Enum):
    """市场类型枚举"""
    HK = "HK"  # 港股
    US = "US"  # 美股
    CN = "CN"  # A股


@dataclass
class VWAPData:
    """VWAP 数据结构"""
    vwap: float  # 成交量加权平均价
    total_volume: float  # 总成交量
    total_turnover: float  # 总成交额
    current_price: float  # 当前价格
    price_deviation: float  # 价格偏离度 (current_price - vwap) / vwap
    timestamp: datetime  # 时间戳


@dataclass
class OrderInfo:
    """订单信息"""
    order_id: str  # 订单ID
    code: str  # 股票代码
    price: float  # 委托价格
    qty: int  # 委托数量
    side: TrdSide  # 买卖方向
    order_type: OrderType  # 订单类型
    status: str  # 订单状态（字符串：FILLED, SUBMITTED, CANCELLED, PARTIAL_FILLED）
    create_time: datetime  # 创建时间
    filled_qty: int = 0  # 已成交数量


class FutuWrapper:
    """
    富途 API 封装类
    
    提供以下功能：
    1. 连接管理（连接、重连、断开）
    2. 市场数据查询（实时价格、VWAP、订单簿）
    3. 持仓查询
    4. 订单管理（下单、撤单、查询订单状态）
    5. VWAP 偏离度计算
    6. 被动挂单逻辑（Bid1 限价单，30秒未成交撤单重挂）
    """

    def __init__(
        self,
        market: MarketType = MarketType.CN,
        host: str = "127.0.0.1",
        port: int = 11111,
        trd_env: TrdEnv = TrdEnv.SIMULATE,
        unlock_password: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化 FutuWrapper
        
        Args:
            market: 市场类型（HK/US/CN）
            host: OpenD 服务地址
            port: OpenD 服务端口
            trd_env: 交易环境（SIMULATE 模拟，REAL 实盘）
            unlock_password: 交易密码（实盘交易需要）
            logger: 日志记录器
        """
        self.market = market
        self.host = host
        self.port = port
        self.trd_env = trd_env
        self.unlock_password = unlock_password
        self.logger = logger or logging.getLogger(__name__)

        # 交易上下文和行情上下文
        self.trd_ctx: Optional[OpenSecTradeContext] = None
        self.quote_ctx: Optional[OpenQuoteContext] = None

        # 订单管理
        self.pending_orders: Dict[str, OrderInfo] = {}  # order_id -> OrderInfo
        self.order_timeout: int = 30  # 订单超时时间（秒）

        # VWAP 缓存（用于计算实时 VWAP）
        self.vwap_cache: Dict[str, VWAPData] = {}  # code -> VWAPData

        # 已订阅的股票代码集合
        self.subscribed_codes: set = set()  # 已订阅K线数据的股票代码
        self.subscribed_orderbook_codes: set = set()  # 已订阅订单簿数据的股票代码

        # 连接状态
        self.is_connected = False

    def connect(self, quote_only: bool = False) -> bool:
        """
        连接到富途 OpenD 服务
        
        Args:
            quote_only: 如果为True，只连接行情上下文（用于获取K线数据等），不连接交易上下文
        
        Returns:
            bool: 连接是否成功
        """
        try:
            # 创建行情上下文
            self.quote_ctx = OpenQuoteContext(host=self.host, port=self.port)
            # 测试连接：尝试获取市场状态（如果失败也不影响，因为获取K线数据可能不需要）
            try:
                market_code = self._get_market_code()
                ret, data = self.quote_ctx.get_market_state([market_code])
                if ret != RET_OK:
                    self.logger.warning(f"Market state check failed: {data}, but continuing...")
                else:
                    # 成功获取市场状态，记录日志
                    self.logger.debug(f"Market state check successful for {market_code}")
            except (ConnectionError, TimeoutError) as e:
                # 如果市场状态检查失败，记录警告但继续（获取历史K线数据可能不需要）
                self.logger.warning(f"Network error in market state check: {e}, but continuing...")
            except ValueError as e:
                # 处理解包错误（可能是API返回格式变化）
                self.logger.warning(f"Market state check failed: {e}, but continuing...")
            except Exception as e:
                # 如果市场状态检查失败，记录警告但继续（获取历史K线数据可能不需要）
                self.logger.warning(f"Unexpected error in market state check: {e}, but continuing...")

            # 如果只需要行情上下文，直接返回
            if quote_only:
                self.is_connected = True
                self.logger.info(
                    f"Successfully connected to Futu OpenD (quote only) ({self.host}:{self.port})"
                )
                return True

            # 创建交易上下文
            if self.market == MarketType.HK:
                self.trd_ctx = OpenHKTradeContext(
                    host=self.host, port=self.port, trd_env=self.trd_env
                )
            elif self.market == MarketType.US:
                self.trd_ctx = OpenUSTradeContext(
                    host=self.host, port=self.port, trd_env=self.trd_env
                )
            else:  # CN (A股)
                # A股使用 OpenSecTradeContext
                # 注意：OpenSecTradeContext 不支持 trd_env 参数，trd_env 在下单时指定
                # filter_trdmarket 参数也可能不支持，需要根据实际API版本调整
                try:
                    # 尝试使用 filter_trdmarket（如果支持）
                    if hasattr(TrdMarket, 'CN'):
                        self.trd_ctx = OpenSecTradeContext(
                            filter_trdmarket=TrdMarket.CN,
                            host=self.host,
                            port=self.port,
                        )
                    else:
                        # 如果不支持 filter_trdmarket，不指定该参数
                        self.trd_ctx = OpenSecTradeContext(
                            host=self.host,
                            port=self.port,
                        )
                except TypeError as e:
                    # 如果 filter_trdmarket 不支持，尝试不指定该参数
                    self.logger.warning(f"OpenSecTradeContext does not support filter_trdmarket: {e}, trying without it")
                    self.trd_ctx = OpenSecTradeContext(
                        host=self.host,
                        port=self.port,
                    )
                except Exception as e:
                    # 其他错误
                    self.logger.error(f"Failed to create OpenSecTradeContext: {e}")
                    raise

            # 解锁交易（实盘交易需要）
            if self.trd_env == TrdEnv.REAL and self.unlock_password:
                ret, data = self.trd_ctx.unlock_trade(self.unlock_password)
                if ret != RET_OK:
                    self.logger.error(f"Failed to unlock trade: {data}")
                    return False

            self.is_connected = True
            # 安全地获取market和trd_env的字符串表示
            market_str = self.market.value if hasattr(self.market, 'value') else str(self.market)
            trd_env_str = self.trd_env.value if hasattr(self.trd_env, 'value') else str(self.trd_env)
            self.logger.info(
                f"Successfully connected to Futu OpenD ({self.host}:{self.port}), "
                f"Market: {market_str}, Env: {trd_env_str}"
            )
            return True

        except Exception as e:
            self.logger.error(f"Failed to connect: {e}", exc_info=True)
            self.is_connected = False
            return False

    def disconnect(self):
        """断开连接"""
        try:
            if self.trd_ctx:
                self.trd_ctx.close()
                self.trd_ctx = None
            if self.quote_ctx:
                self.quote_ctx.close()
                self.quote_ctx = None
            self.is_connected = False
            # 清理订阅状态
            self.subscribed_codes.clear()
            self.subscribed_orderbook_codes.clear()
            self.logger.info("Disconnected from Futu OpenD")
        except Exception as e:
            self.logger.error(f"Error during disconnect: {e}", exc_info=True)

    def reconnect(self) -> bool:
        """重连"""
        self.disconnect()
        time.sleep(1)  # 等待1秒后重连
        return self.connect()

    def _get_market_code(self) -> str:
        """获取市场代码"""
        market_map = {
            MarketType.HK: "HK",
            MarketType.US: "US",
            MarketType.CN: "SH",  # A股默认使用上海市场
        }
        return market_map.get(self.market, "HK")

    def _format_code(self, code: str) -> str:
        """
        格式化股票代码
        
        Args:
            code: 股票代码（如 "00700" 或 "HK.00700" 或 "000789.SZ"）
            
        Returns:
            str: 格式化后的代码（如 "HK.00700" 或 "SZ.000789"）
        """
        if "." in code:
            # 如果已经包含点，检查格式
            parts = code.split(".")
            if len(parts) == 2:
                # 格式如 "000789.SZ" 或 "600000.SH"
                if parts[0].isdigit() and parts[1] in ["SZ", "SH"]:
                    # 富途API格式：SZ.000789 或 SH.600000
                    return f"{parts[1]}.{parts[0]}"
                # 格式如 "HK.00700" 或 "US.AAPL"，直接返回
                elif parts[0] in ["HK", "US", "CN"]:
                    return code
            # 格式如 "CN.000789.SZ"，直接返回
            elif len(parts) == 3:
                return code
            # 其他格式，直接返回
            return code
        
        # 没有点，添加市场前缀（默认格式）
        market_prefix = self._get_market_code()
        return f"{market_prefix}.{code}"

    # ==================== 市场数据查询 ====================

    def get_market_snapshot(self, codes: List[str]) -> Dict[str, Dict]:
        """
        获取市场快照数据
        
        Args:
            codes: 股票代码列表
            
        Returns:
            Dict[str, Dict]: {code: snapshot_data}
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return {}

        formatted_codes = [self._format_code(code) for code in codes]
        ret, data = self.quote_ctx.get_market_snapshot(formatted_codes)

        if ret != RET_OK:
            self.logger.error(f"Failed to get market snapshot: {data}")
            return {}

        result = {}
        if data is None or len(data) == 0:
            self.logger.warning("Market snapshot data is empty")
            return result
        
        for _, row in data.iterrows():
            code = row.get("code", "")
            if not code:
                continue
            result[code] = {
                "last_price": row.get("last_price", 0.0),
                "open_price": row.get("open_price", 0.0),
                "high_price": row.get("high_price", 0.0),
                "low_price": row.get("low_price", 0.0),
                "prev_close_price": row.get("prev_close_price", 0.0),
                "volume": row.get("volume", 0),
                "turnover": row.get("turnover", 0.0),
                "bid_price": row.get("bid_price", [0.0])[0] if isinstance(row.get("bid_price"), list) else row.get("bid_price", 0.0),
                "ask_price": row.get("ask_price", [0.0])[0] if isinstance(row.get("ask_price"), list) else row.get("ask_price", 0.0),
                "suspension": bool(row.get("suspension", False)) if pd.notna(row.get("suspension")) else False,
            }

        return result

    def get_stock_basicinfo(self, codes: List[str], market: str = "CN") -> Dict[str, Dict]:
        """
        获取股票基本信息
        
        Args:
            codes: 股票代码列表
            market: 市场代码（CN/HK/US）
            
        Returns:
            Dict[str, Dict]: {code: basic_info}
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return {}

        formatted_codes = [self._format_code(code) for code in codes]
        ret, data = self.quote_ctx.get_stock_basicinfo(market=market, stock_list=formatted_codes)

        if ret != RET_OK:
            self.logger.error(f"Failed to get stock basicinfo: {data}")
            return {}

        result = {}
        if data is None or len(data) == 0:
            self.logger.warning("Stock basicinfo data is empty")
            return result
        
        for _, row in data.iterrows():
            code = row.get("code", "")
            if not code:
                continue
            result[code] = {
                "code": code,
                "name": row.get("name", ""),
                "lot_size": row.get("lot_size", 0),
                "stock_type": row.get("stock_type", ""),
                "stock_owner": row.get("stock_owner", ""),  # 可能包含A股通信息
                "stock_child_type": row.get("stock_child_type", ""),
            }

        return result

    def is_stock_connect_eligible(self, code: str) -> bool:
        """
        检查股票是否是A股通（深沪港通）股票
        
        注意：富途API可能没有直接的方法查询是否是A股通，这里使用以下策略：
        1. 对于A股市场（CN），大部分A股都是A股通的，除非有明确标识说明不是
        2. 可以通过stock_basicinfo的stock_owner字段来判断
        3. 如果无法确定，默认返回True（不进行过滤），避免误过滤
        
        Args:
            code: 股票代码
            
        Returns:
            bool: 如果是A股通股票返回True，否则返回False
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.warning("Not connected to Futu OpenD, cannot check stock connect eligibility")
            return True  # 如果无法连接，默认返回True，不进行过滤
        
        try:
            formatted_code = self._format_code(code)
            
            # 方法1: 尝试获取股票基本信息
            basicinfo = self.get_stock_basicinfo([code], market="CN")
            
            info = None
            if formatted_code in basicinfo:
                info = basicinfo[formatted_code]
            elif code in basicinfo:
                info = basicinfo[code]
            
            if info:
                stock_owner = str(info.get("stock_owner", "")).upper()
                stock_type = str(info.get("stock_type", "")).upper()
                stock_child_type = str(info.get("stock_child_type", "")).upper()
                
                # 检查是否有明确的A股通标识
                # 注意：富途API的stock_owner字段可能包含"港股通"等信息
                connect_keywords = ["港股通", "沪港通", "深港通", "STOCK_CONNECT", "CONNECT", "GANGTONG"]
                for keyword in connect_keywords:
                    if keyword.upper() in stock_owner or keyword.upper() in stock_child_type:
                        return True
                
                # 检查是否是ST、*ST等特殊股票（这些通常不是A股通）
                if "ST" in stock_type or "*ST" in stock_type:
                    # ST股票通常不是A股通，但为了安全起见，这里不直接返回False
                    # 而是继续其他检查
                    pass
                
                # 如果stock_type明确不是A股类型，返回False
                if stock_type and "STOCK" not in stock_type.upper() and "A" not in stock_type.upper():
                    # 可能是其他类型的股票（如B股、H股等）
                    if "B" in stock_type.upper() or "H" in stock_type.upper():
                        return False
            
            # 方法2: 对于A股市场，默认认为大部分A股都是A股通的
            # 只有明确不是A股通的才返回False
            if self.market == MarketType.CN:
                # A股市场，默认认为是A股通的
                # 注意：这个假设可能不够准确，但富途API可能没有更直接的方法
                # 如果需要更精确的判断，可能需要维护一个A股通股票列表
                # 或者使用富途API的其他接口（如get_stock_filter）来筛选A股通股票
                self.logger.debug(f"Stock {code} is A股 market, assuming A股通 eligible")
                return True
            else:
                # 非A股市场，返回False
                self.logger.debug(f"Stock {code} is not A股 market, not A股通 eligible")
                return False
                
        except Exception as e:
            self.logger.warning(f"Error checking stock connect eligibility for {code}: {e}, assuming eligible")
            return True  # 如果出错，默认返回True，不进行过滤

    def get_order_book(self, code: str) -> Optional[Dict]:
        """
        获取订单簿数据
        
        Args:
            code: 股票代码
            
        Returns:
            Dict: 订单簿数据，包含 bid_price, bid_volume, ask_price, ask_volume
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        formatted_code = self._format_code(code)
        
        # 如果还没有订阅该股票的订单簿数据，先订阅
        if formatted_code not in self.subscribed_orderbook_codes:
            ret_sub, err_msg = self.quote_ctx.subscribe(formatted_code, [SubType.ORDER_BOOK])
            if ret_sub == RET_OK:
                self.subscribed_orderbook_codes.add(formatted_code)
                self.logger.debug(f"Subscribed to order book data for {code}")
            else:
                self.logger.warning(f"Failed to subscribe to order book data for {code}: {err_msg}")
                # 即使订阅失败，也尝试获取数据（可能已经订阅过了）
        
        ret, data = self.quote_ctx.get_order_book(formatted_code)

        if ret != RET_OK:
            self.logger.error(f"Failed to get order book for {code}: {data}")
            return None

        if data is None:
            return None
        
        # 富途API返回的是字典格式，不是DataFrame
        # 字典结构：{'code': '...', 'name': '...', 'Bid': [(price, volume, ...), ...], 'Ask': [(price, volume, ...), ...]}
        if isinstance(data, dict):
            # 提取买一价和卖一价
            bid_price = 0.0
            bid_volume = 0
            ask_price = 0.0
            ask_volume = 0
            
            # Bid 和 Ask 是列表，每个元素是元组 (price, volume, order_qty, {order_details})
            if "Bid" in data and isinstance(data["Bid"], list) and len(data["Bid"]) > 0:
                bid_tuple = data["Bid"][0]
                if isinstance(bid_tuple, (list, tuple)) and len(bid_tuple) >= 2:
                    bid_price = float(bid_tuple[0])
                    bid_volume = int(bid_tuple[1])
            
            if "Ask" in data and isinstance(data["Ask"], list) and len(data["Ask"]) > 0:
                ask_tuple = data["Ask"][0]
                if isinstance(ask_tuple, (list, tuple)) and len(ask_tuple) >= 2:
                    ask_price = float(ask_tuple[0])
                    ask_volume = int(ask_tuple[1])
            
            return {
                "bid_price": bid_price,
                "bid_volume": bid_volume,
                "ask_price": ask_price,
                "ask_volume": ask_volume,
            }
        elif isinstance(data, pd.DataFrame):
            # 兼容DataFrame格式（如果API返回的是DataFrame）
            if len(data) == 0:
                return None
            row = data.iloc[0]
            return {
                "bid_price": row.get("Bid[0]", 0.0),
                "bid_volume": row.get("BidVol[0]", 0),
                "ask_price": row.get("Ask[0]", 0.0),
                "ask_volume": row.get("AskVol[0]", 0),
            }
        else:
            self.logger.error(f"Unexpected data type from get_order_book: {type(data)}")
            return None

    def get_cur_kline(
        self, code: str, ktype: str = "K_1M", count: int = 240
    ) -> Optional[pd.DataFrame]:
        """
        获取当前 K 线数据
        
        Args:
            code: 股票代码
            ktype: K 线类型（K_1M, K_5M, K_DAY 等）
            count: 获取的 K 线数量（最多1000）
            
        Returns:
            pd.DataFrame: K 线数据
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        formatted_code = self._format_code(code)
        
        # 如果还没有订阅该股票的K线数据，先订阅
        if formatted_code not in self.subscribed_codes:
            # 根据ktype确定订阅类型（注意：SubType使用K_1M而不是KL_1M）
            if ktype == "K_1M":
                sub_type = SubType.K_1M
            elif ktype == "K_5M":
                sub_type = SubType.K_5M
            elif ktype == "K_DAY":
                sub_type = SubType.K_DAY
            else:
                # 默认订阅1分钟K线
                sub_type = SubType.K_1M
            
            ret_sub, err_msg = self.quote_ctx.subscribe(formatted_code, [sub_type])
            if ret_sub == RET_OK:
                self.subscribed_codes.add(formatted_code)
                self.logger.debug(f"Subscribed to {ktype} data for {code}")
            else:
                self.logger.warning(f"Failed to subscribe to {ktype} data for {code}: {err_msg}")
                # 即使订阅失败，也尝试获取数据（可能已经订阅过了）
        
        # 注意：富途API使用 num 参数而不是 count
        ret, data = self.quote_ctx.get_cur_kline(formatted_code, num=count, ktype=ktype)

        if ret != RET_OK:
            self.logger.error(f"Failed to get K-line for {code}: {data}")
            return None

        return data

    def get_history_kline(
        self,
        code: str,
        start: str,
        end: str,
        ktype: str = "K_1M",
        count: int = 10000,
    ) -> Optional[pd.DataFrame]:
        """
        获取历史 K 线数据
        
        Args:
            code: 股票代码
            start: 开始日期（YYYY-MM-DD）
            end: 结束日期（YYYY-MM-DD）
            ktype: K 线类型（K_1M, K_5M, K_DAY 等）
            count: 最大获取数量
            
        Returns:
            pd.DataFrame: K 线数据
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        formatted_code = self._format_code(code)
        
        # 确保 start 和 end 是字符串类型
        start = str(start)
        end = str(end)
        
        # 转换日期格式：YYYYMMDD -> YYYY-MM-DD
        if len(start) == 8:
            start = f"{start[:4]}-{start[4:6]}-{start[6:8]}"
        if len(end) == 8:
            end = f"{end[:4]}-{end[4:6]}-{end[6:8]}"
        
        try:
            # 移除debug日志，只在错误时记录日志
            
            result = self.quote_ctx.request_history_kline(
                code=formatted_code,
                start=start,
                end=end,
                ktype=ktype,
                max_count=count,
            )
            
            # 移除debug日志，只在错误时记录日志
            
            # 处理返回值（可能是2个或3个值）
            if isinstance(result, tuple):
                if len(result) == 2:
                    ret, data = result
                    page_req_key = None
                elif len(result) == 3:
                    ret, data, page_req_key = result
                else:
                    self.logger.error(
                        f"Unexpected return value format from request_history_kline: "
                        f"expected 2 or 3 values, got {len(result)}. Result: {result}"
                    )
                    return None
            else:
                self.logger.error(
                    f"Unexpected return type from request_history_kline: {type(result)}, value: {result}"
                )
                return None

            if ret != RET_OK:
                self.logger.error(f"Failed to get history K-line for {code}: {data}")
                return None

            if data is None or (isinstance(data, pd.DataFrame) and len(data) == 0):
                self.logger.warning(f"No K-line data returned for {code}")
                return None

            return data
            
        except ValueError as e:
            # 如果解包失败，尝试查看实际返回值
            self.logger.error(
                f"Failed to unpack return value from request_history_kline for {code}: {e}. "
                f"Code format: {formatted_code}, Start: {start}, End: {end}"
            )
            # 尝试直接调用看看返回值
            try:
                result = self.quote_ctx.request_history_kline(
                    code=formatted_code,
                    start=start,
                    end=end,
                    ktype=ktype,
                    max_count=count,
                )
                self.logger.error(f"Actual return value: {result}, type: {type(result)}")
            except Exception as e2:
                self.logger.error(f"Error in retry: {e2}")
            return None
        except Exception as e:
            self.logger.error(f"Unexpected error getting history K-line for {code}: {e}", exc_info=True)
            return None

    def get_rt_ticker(self, code: str) -> Optional[pd.DataFrame]:
        """
        获取实时逐笔数据
        
        Args:
            code: 股票代码
            
        Returns:
            pd.DataFrame: 逐笔数据
        """
        if not self.is_connected or not self.quote_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        formatted_code = self._format_code(code)
        # 注意：需要先订阅才能获取实时数据
        ret, data = self.quote_ctx.get_rt_ticker(formatted_code, num=1000)

        if ret != RET_OK:
            self.logger.error(f"Failed to get RT ticker for {code}: {data}")
            return None

        return data

    # ==================== VWAP 计算 ====================

    def calculate_realtime_vwap(self, code: str) -> Optional[VWAPData]:
        """
        计算实时 VWAP（成交量加权平均价）
        
        方法：从分时 K 线数据计算成交额/成交量得到实时 VWAP
        
        Args:
            code: 股票代码
            
        Returns:
            VWAPData: VWAP 数据，如果计算失败返回 None
        """
        try:
            # 获取当前分钟 K 线数据（获取当日所有分钟数据）
            kline_data = self.get_cur_kline(code, ktype="K_1M", count=240)

            if kline_data is None or len(kline_data) == 0:
                self.logger.warning(f"No K-line data available for {code}")
                return None

            # 计算总成交额和总成交量
            total_turnover = kline_data["turnover"].sum()  # 总成交额
            total_volume = kline_data["volume"].sum()  # 总成交量

            if total_volume == 0:
                self.logger.warning(f"Zero volume for {code}")
                return None

            # 计算 VWAP = 总成交额 / 总成交量
            vwap = total_turnover / total_volume

            # 获取当前价格（最新 K 线的收盘价）
            current_price = kline_data.iloc[-1]["close"]

            # 计算价格偏离度
            price_deviation = (current_price - vwap) / vwap if vwap > 0 else 0.0

            vwap_data = VWAPData(
                vwap=vwap,
                total_volume=total_volume,
                total_turnover=total_turnover,
                current_price=current_price,
                price_deviation=price_deviation,
                timestamp=datetime.now(),
            )

            # 更新缓存
            self.vwap_cache[code] = vwap_data

            self.logger.debug(
                f"VWAP for {code}: {vwap:.4f}, Current: {current_price:.4f}, "
                f"Deviation: {price_deviation*100:.2f}%"
            )

            return vwap_data

        except Exception as e:
            self.logger.error(f"Failed to calculate VWAP for {code}: {e}", exc_info=True)
            return None

    def get_vwap_deviation(self, code: str) -> Optional[float]:
        """
        获取 VWAP 偏离度
        
        Args:
            code: 股票代码
            
        Returns:
            float: 价格偏离度 (current_price - vwap) / vwap，如果计算失败返回 None
        """
        vwap_data = self.calculate_realtime_vwap(code)
        if vwap_data is None:
            return None
        return vwap_data.price_deviation

    # ==================== 持仓查询 ====================

    def get_positions(self, refresh_cache: bool = False) -> pd.DataFrame:
        """
        查询持仓
        
        Args:
            refresh_cache: 是否强制向服务器请求最新数据。交易完成后建议传 True，
                避免 OpenD 缓存未及时更新导致实际持仓显示为 0。
        
        Returns:
            pd.DataFrame: 持仓数据（可能包含 cost_price, cost_date 等字段）
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return pd.DataFrame()

        ret, data = self.trd_ctx.position_list_query(trd_env=self.trd_env, refresh_cache=refresh_cache)

        if ret != RET_OK:
            self.logger.error(f"Failed to query positions: {data}")
            return pd.DataFrame()

        # 记录持仓数据的字段以便调试
        if not data.empty:
            self.logger.debug(f"Position data columns: {list(data.columns)}")
            self.logger.debug(f"Position data sample:\n{data.head()}")

        return data
    
    def get_today_deals(self, date: Optional[str] = None) -> pd.DataFrame:
        """
        查询当天的成交记录（用于判断哪些股票是当天买入的）
        
        注意：模拟交易环境不支持查询成交记录，会返回空DataFrame，调用方应使用交易日志作为备用方案
        
        Args:
            date: 交易日期（YYYYMMDD），如果为None则使用今天
            
        Returns:
            pd.DataFrame: 当天的成交记录（模拟交易环境返回空DataFrame）
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return pd.DataFrame()
        
        # 检查是否为模拟交易环境
        trd_env_str = self.trd_env.value if hasattr(self.trd_env, 'value') else str(self.trd_env)
        if self.trd_env == TrdEnv.SIMULATE:
            self.logger.debug(
                f"Simulated trading environment does not support deal list query, "
                f"will use trade logs for T+1 rule checking"
            )
            return pd.DataFrame()
        
        # 如果没有指定日期，使用今天
        if date is None:
            today = datetime.now().date()
        else:
            today = datetime.strptime(date, "%Y%m%d").date()
        
        # 查询当天的成交记录
        start_time = f"{today.strftime('%Y-%m-%d')} 00:00:00"
        end_time = f"{today.strftime('%Y-%m-%d')} 23:59:59"
        
        try:
            ret, data = self.trd_ctx.history_deal_list_query(
                start=start_time,
                end=end_time,
                trd_env=self.trd_env
            )
            
            if ret != RET_OK:
                # 检查是否是模拟交易不支持的错误
                error_msg = str(data) if data else ""
                if "simulated" in error_msg.lower() or "simulate" in error_msg.lower():
                    self.logger.debug(
                        f"Simulated trading does not support deal list query: {error_msg}, "
                        f"will use trade logs for T+1 rule checking"
                    )
                else:
                    self.logger.warning(f"Failed to query today's deals: {data}")
                return pd.DataFrame()
            
            if data is None or len(data) == 0:
                self.logger.debug(f"No deals found for {date}")
                return pd.DataFrame()
            
            # 记录成交记录的字段以便调试
            self.logger.debug(f"Deal data columns: {list(data.columns)}")
            self.logger.debug(f"Found {len(data)} deals for {date}")
            
            return data
        except Exception as e:
            error_msg = str(e).lower()
            if "simulated" in error_msg or "simulate" in error_msg:
                self.logger.debug(
                    f"Simulated trading does not support deal list query: {e}, "
                    f"will use trade logs for T+1 rule checking"
                )
            else:
                self.logger.warning(f"Error querying today's deals: {e}")
            return pd.DataFrame()

    def get_account_info(self) -> Optional[Dict]:
        """
        查询账户信息
        
        Returns:
            Dict: 账户信息
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        ret, data = self.trd_ctx.accinfo_query(trd_env=self.trd_env)

        if ret != RET_OK:
            self.logger.error(f"Failed to query account info: ret={ret}, data={data}")
            return None

        if data is None:
            self.logger.error("Account info data is None")
            return None
        
        # 处理返回的数据格式（可能是DataFrame或字典）
        if isinstance(data, pd.DataFrame):
            if len(data) == 0:
                self.logger.error("Account info DataFrame is empty")
                return None
            row = data.iloc[0]
            
            # 辅助函数：安全地将值转换为float，处理N/A和NaN
            def safe_float(value, default=0.0):
                if pd.isna(value) or value == 'N/A' or value == '':
                    return default
                try:
                    return float(value)
                except (ValueError, TypeError):
                    return default
            
            # 尝试多种可能的字段名
            total_assets = safe_float(row.get("total_assets", 0.0))
            cash = safe_float(row.get("cash", 0.0))
            market_val = safe_float(row.get("market_val", 0.0))
            power = safe_float(row.get("power", 0.0))
            
            # 如果power为0，尝试使用其他可用资金字段
            # 对于CN市场，尝试使用cn_cash或cn_avl_withdrawal_cash
            if power == 0.0:
                # 尝试CN市场的可用资金字段
                cn_cash = safe_float(row.get("cn_cash", 0.0))
                cn_avl_withdrawal_cash = safe_float(row.get("cn_avl_withdrawal_cash", 0.0))
                net_cash_power = safe_float(row.get("net_cash_power", 0.0))
                
                # 优先使用可用提取现金，其次是现金，最后是net_cash_power
                if cn_avl_withdrawal_cash > 0:
                    power = cn_avl_withdrawal_cash
                    self.logger.info(f"Using cn_avl_withdrawal_cash as power: {power:,.2f}")
                elif cn_cash > 0:
                    power = cn_cash
                    self.logger.info(f"Using cn_cash as power: {power:,.2f}")
                elif net_cash_power > 0:
                    power = net_cash_power
                    self.logger.info(f"Using net_cash_power as power: {power:,.2f}")
                elif cash > 0:
                    power = cash
                    self.logger.info(f"Using cash as power: {power:,.2f}")
                else:
                    self.logger.warning(
                        f"All power-related fields are 0 or N/A: "
                        f"power={row.get('power')}, cn_cash={row.get('cn_cash')}, "
                        f"cn_avl_withdrawal_cash={row.get('cn_avl_withdrawal_cash')}, "
                        f"net_cash_power={row.get('net_cash_power')}, cash={row.get('cash')}"
                    )
            
            account_info = {
                "total_assets": total_assets,
                "cash": cash,
                "market_val": market_val,
                "power": power,  # 可用资金
            }
        elif isinstance(data, dict):
            # 辅助函数：安全地将值转换为float，处理N/A和NaN
            def safe_float(value, default=0.0):
                if value == 'N/A' or value == '' or value is None:
                    return default
                try:
                    return float(value)
                except (ValueError, TypeError):
                    return default
            
            # 如果返回的是字典格式
            power = safe_float(data.get("power", 0.0))
            # 如果power为0，尝试使用其他字段
            if power == 0.0:
                power = safe_float(data.get("cn_avl_withdrawal_cash", data.get("cn_cash", data.get("net_cash_power", data.get("cash", 0.0)))))
            
            account_info = {
                "total_assets": safe_float(data.get("total_assets", data.get("TotalAssets", 0.0))),
                "cash": safe_float(data.get("cash", data.get("Cash", 0.0))),
                "market_val": safe_float(data.get("market_val", data.get("MarketVal", 0.0))),
                "power": power,  # 可用资金
            }
        else:
            self.logger.error(f"Unexpected account info data type: {type(data)}, data: {data}")
            return None
        
        self.logger.info(
            f"Account info parsed: total_assets={account_info['total_assets']:,.2f}, "
            f"cash={account_info['cash']:,.2f}, market_val={account_info['market_val']:,.2f}, "
            f"power={account_info['power']:,.2f}"
        )
        
        return account_info

    # ==================== 订单管理 ====================

    def place_order(
        self,
        code: str,
        price: float,
        qty: int,
        side: TrdSide = TrdSide.BUY,
        order_type: OrderType = OrderType.NORMAL,
    ) -> Optional[str]:
        """
        下单
        
        Args:
            code: 股票代码
            price: 委托价格
            qty: 委托数量
            side: 买卖方向（BUY/SELL）
            order_type: 订单类型（NORMAL 普通单）
            
        Returns:
            str: 订单ID，如果下单失败返回 None
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        formatted_code = self._format_code(code)

        # 记录交易环境信息
        trd_env_str = self.trd_env.value if hasattr(self.trd_env, 'value') else str(self.trd_env)
        self.logger.info(
            f"Placing order: code={formatted_code}, price={price:.4f}, qty={qty}, "
            f"side={side}, order_type={order_type}, trd_env={trd_env_str}"
        )
        
        ret, data = self.trd_ctx.place_order(
            price=price,
            qty=qty,
            code=formatted_code,
            trd_side=side,
            order_type=order_type,
            trd_env=self.trd_env,
        )

        if ret != RET_OK:
            self.logger.error(f"Failed to place order for {code}: ret={ret}, data={data}")
            return None

        # 记录返回的完整数据以便调试
        self.logger.debug(f"Place order response: {data}")
        if isinstance(data, pd.DataFrame):
            self.logger.debug(f"Place order response columns: {list(data.columns)}")
            self.logger.debug(f"Place order response data:\n{data}")

        order_id = data["order_id"].iloc[0] if "order_id" in data.columns else None

        if order_id:
            # 记录订单信息
            order_info = OrderInfo(
                order_id=str(order_id),
                code=formatted_code,
                price=price,
                qty=qty,
                side=side,
                order_type=order_type,
                status="SUBMITTED",  # 使用字符串而不是枚举
                create_time=datetime.now(),
            )
            self.pending_orders[str(order_id)] = order_info

            side_str = side.value if hasattr(side, 'value') else str(side)
            self.logger.info(
                f"Order placed successfully: order_id={order_id}, {side_str} {qty} shares of {code} @ {price:.4f}, "
                f"trd_env={trd_env_str}"
            )
        else:
            self.logger.error(f"Order placed but order_id is None, response data: {data}")

        return order_id

    def cancel_order(self, order_id: str) -> bool:
        """
        撤单
        
        Args:
            order_id: 订单ID
            
        Returns:
            bool: 撤单是否成功
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return False

        ret, data = self.trd_ctx.order_list_query(
            order_id=order_id, trd_env=self.trd_env
        )

        if ret != RET_OK:
            self.logger.error(f"Failed to query order {order_id}: {data}")
            return False

        if data is None or len(data) == 0:
            self.logger.warning(f"Order {order_id} not found")
            return False

        # 获取订单信息
        row = data.iloc[0]
        status = str(row.get("order_status", ""))
        # 已成交/已撤单的订单无需撤单，直接视为成功
        if status in ("FILLED", "FILLED_ALL", "CANCELLED", "CANCELED", "PARTIAL_CANCEL"):
            self.logger.info(f"Order {order_id} already {status}, skip cancel")
            if order_id in self.pending_orders:
                del self.pending_orders[order_id]
            return True

        code = row["code"]
        qty = row.get("qty", 0)
        price = row.get("price", 0.0)

        ret, data = self.trd_ctx.modify_order(
            modify_order_op=ModifyOrderOp.CANCEL,
            order_id=order_id,
            qty=qty,  # 必需参数，虽然取消订单时不使用
            price=price,  # 必需参数，虽然取消订单时不使用
            trd_env=self.trd_env,
        )

        if ret != RET_OK:
            self.logger.error(f"Failed to cancel order {order_id}: {data}")
            return False

        # 从待处理订单中移除
        if order_id in self.pending_orders:
            del self.pending_orders[order_id]

        self.logger.info(f"Order cancelled: {order_id}")
        return True

    def query_order_status(self, order_id: str) -> Optional[str]:
        """
        查询订单状态
        
        Args:
            order_id: 订单ID
            
        Returns:
            str: 订单状态字符串（如 "FILLED", "SUBMITTED", "CANCELLED", "PARTIAL_FILLED"），如果查询失败返回 None
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        trd_env_str = self.trd_env.value if hasattr(self.trd_env, 'value') else str(self.trd_env)
        ret, data = self.trd_ctx.order_list_query(
            order_id=order_id, trd_env=self.trd_env
        )

        if ret != RET_OK:
            self.logger.error(f"Failed to query order {order_id} (trd_env={trd_env_str}): ret={ret}, data={data}")
            return None

        if data is None or len(data) == 0:
            self.logger.warning(f"Order {order_id} not found in trd_env={trd_env_str}")
            return None

        # 记录订单的完整信息以便调试（只在debug级别记录，避免日志过多）
        row = data.iloc[0]
        status_str = row["order_status"]
        code = row.get("code", "N/A")
        price = row.get("price", 0.0)
        qty = row.get("qty", 0)
        dealt_qty = row.get("dealt_qty", 0)
        
        # 直接返回字符串状态，让调用方处理
        status_str_clean = str(status_str) if status_str else None
        
        # 只在debug级别记录详细信息，避免日志过多
        self.logger.debug(
            f"Order {order_id} query result (trd_env={trd_env_str}): "
            f"status={status_str_clean}, code={code}, price={price:.4f}, "
            f"qty={qty}, dealt_qty={dealt_qty}"
        )
        return status_str_clean
    
    def query_order_detail(self, order_id: str) -> Optional[Dict]:
        """
        查询订单详细信息
        
        Args:
            order_id: 订单ID
            
        Returns:
            Dict: 订单详细信息，如果查询失败返回 None
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return None

        ret, data = self.trd_ctx.order_list_query(
            order_id=order_id, trd_env=self.trd_env
        )

        if ret != RET_OK:
            self.logger.error(f"Failed to query order detail for {order_id}: {data}")
            return None

        if data is None or len(data) == 0:
            return None

        row = data.iloc[0]
        # 提取订单详细信息
        order_detail = {
            "order_id": str(row.get("order_id", "")),
            "code": str(row.get("code", "")),
            "order_status": str(row.get("order_status", "")),
            "price": float(row.get("price", 0.0)) if pd.notna(row.get("price")) else 0.0,
            "qty": int(row.get("qty", 0)) if pd.notna(row.get("qty")) else 0,
            "dealt_qty": int(row.get("dealt_qty", 0)) if pd.notna(row.get("dealt_qty")) else 0,
            "dealt_avg_price": float(row.get("dealt_avg_price", 0.0)) if pd.notna(row.get("dealt_avg_price")) else 0.0,
            "create_time": str(row.get("create_time", "")),
            "updated_time": str(row.get("updated_time", "")),
        }
        return order_detail

    def get_today_history_orders(self) -> pd.DataFrame:
        """
        查询当日历史订单（含已成交 FILLED_ALL），用于 Summary 统计。
        order_list_query 只返回未完成订单，已成交订单需用此接口。
        """
        if not self.is_connected or not self.trd_ctx:
            self.logger.error("Not connected to Futu OpenD")
            return pd.DataFrame()

        today = datetime.now().date()
        start = f"{today.strftime('%Y-%m-%d')} 00:00:00"
        end = f"{today.strftime('%Y-%m-%d')} 23:59:59"

        try:
            ret, data = self.trd_ctx.history_order_list_query(
                start=start,
                end=end,
                trd_env=self.trd_env,
            )
            if ret != RET_OK:
                self.logger.warning(f"history_order_list_query failed: {data}")
                return pd.DataFrame()
            return data if data is not None and len(data) > 0 else pd.DataFrame()
        except Exception as e:
            self.logger.warning(f"history_order_list_query error: {e}")
            return pd.DataFrame()

    def update_pending_orders(self):
        """更新待处理订单的状态"""
        if not self.is_connected or not self.trd_ctx:
            return

        for order_id, order_info in list(self.pending_orders.items()):
            status = self.query_order_status(order_id)
            if status:
                order_info.status = status

                # 如果订单已完全成交或已取消，从待处理列表中移除
                if status in ["FILLED", "CANCELLED"]:
                    del self.pending_orders[order_id]
                    self.logger.info(
                        f"Order {order_id} finished with status: {status}"
                    )

    # ==================== 被动挂单逻辑 ====================

    def place_passive_order(
        self,
        code: str,
        qty: int,
        side: TrdSide = TrdSide.BUY,
        max_retries: int = 3,
    ) -> Optional[str]:
        """
        被动挂单：以 Bid1（买一价）挂限价单，30秒未成交则撤单重挂
        
        Args:
            code: 股票代码
            qty: 委托数量
            side: 买卖方向（BUY/SELL）
            max_retries: 最大重试次数
            
        Returns:
            str: 最终订单ID，如果失败返回 None
        """
        formatted_code = self._format_code(code)

        for attempt in range(max_retries):
            # 获取订单簿，获取 Bid1 价格
            order_book = self.get_order_book(formatted_code)
            if order_book is None:
                self.logger.error(f"Failed to get order book for {code}")
                return None

            # 确定挂单价格
            if side == TrdSide.BUY:
                # 买入：以 Bid1 价格挂单
                price = order_book["bid_price"]
                if price <= 0:
                    self.logger.error(f"Invalid bid price for {code}: {price}")
                    return None
            else:
                # 卖出：以 Ask1 价格挂单
                price = order_book["ask_price"]
                if price <= 0:
                    self.logger.error(f"Invalid ask price for {code}: {price}")
                    return None

            # 下单
            order_id = self.place_order(
                code=formatted_code,
                price=price,
                qty=qty,
                side=side,
                order_type=OrderType.NORMAL,
            )

            if order_id is None:
                self.logger.error(f"Failed to place order for {code} (attempt {attempt+1})")
                if attempt < max_retries - 1:
                    time.sleep(1)  # 等待1秒后重试
                continue

            # 等待订单成交（最多等待30秒）
            start_time = time.time()
            while time.time() - start_time < self.order_timeout:
                status = self.query_order_status(order_id)
                if status is None:
                    break

                if status == "FILLED":
                    self.logger.info(
                        f"Order {order_id} filled successfully for {code}"
                    )
                    return order_id

                if status == "CANCELLED":
                    self.logger.warning(
                        f"Order {order_id} was cancelled for {code}"
                    )
                    break

                time.sleep(1)  # 每秒检查一次

            # 如果30秒内未成交，撤单
            self.logger.info(
                f"Order {order_id} not filled within {self.order_timeout}s, cancelling..."
            )
            self.cancel_order(order_id)

            if attempt < max_retries - 1:
                self.logger.info(
                    f"Retrying order placement for {code} (attempt {attempt+2}/{max_retries})"
                )
                time.sleep(1)  # 等待1秒后重试

        self.logger.error(
            f"Failed to place passive order for {code} after {max_retries} attempts"
        )
        return None

    def __enter__(self):
        """上下文管理器入口"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.disconnect()
