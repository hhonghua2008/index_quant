# FutuWrapper.py 使用说明

## 概述

`FutuWrapper.py` 是富途 Open API 的封装模块，提供了完整的交易功能封装，重点实现了：

1. **VWAP 偏离度计算**：从富途 API 获取当前分时线，计算成交额/成交量得到实时 VWAP
2. **订单管理**：被动挂单逻辑，以 Bid1 价格挂限价单，30秒未成交则撤单重挂

## 核心功能

### 1. VWAP 偏离度计算

#### `calculate_realtime_vwap(code: str) -> Optional[VWAPData]`

计算实时 VWAP（成交量加权平均价）

**实现逻辑**：
- 从富途 API 获取当日所有分钟 K 线数据（最多240根）
- 计算总成交额和总成交量
- VWAP = 总成交额 / 总成交量
- 计算当前价格与 VWAP 的偏离度

**返回数据结构**：
```python
@dataclass
class VWAPData:
    vwap: float  # 成交量加权平均价
    total_volume: float  # 总成交量
    total_turnover: float  # 总成交额
    current_price: float  # 当前价格
    price_deviation: float  # 价格偏离度 (current_price - vwap) / vwap
    timestamp: datetime  # 时间戳
```

**使用示例**：
```python
from service.FutuWrapper import FutuWrapper, MarketType

wrapper = FutuWrapper(market=MarketType.CN)
wrapper.connect()

# 计算 VWAP
vwap_data = wrapper.calculate_realtime_vwap("000001")
if vwap_data:
    print(f"VWAP: {vwap_data.vwap:.4f}")
    print(f"当前价格: {vwap_data.current_price:.4f}")
    print(f"偏离度: {vwap_data.price_deviation*100:.2f}%")
    
    # 判断是否应该加速下单（价格 < VWAP）
    if vwap_data.price_deviation < 0:
        print("价格低于 VWAP，可以加速下单")
    else:
        print("价格高于 VWAP，应该延迟下单")
```

### 2. 被动挂单逻辑

#### `place_passive_order(code: str, qty: int, side: TrdSide = TrdSide.BUY, max_retries: int = 3) -> Optional[str]`

被动挂单：以 Bid1（买一价）挂限价单，30秒未成交则撤单重挂

**实现逻辑**：
1. 获取订单簿，获取 Bid1 价格（买入）或 Ask1 价格（卖出）
2. 以该价格挂限价单
3. 等待最多30秒，检查订单是否成交
4. 如果30秒内未成交，撤单并重新挂单（最多重试3次）

**使用示例**：
```python
from futu import TrdSide

# 被动买入挂单
order_id = wrapper.place_passive_order(
    code="000001",
    qty=100,
    side=TrdSide.BUY,
    max_retries=3
)

if order_id:
    print(f"订单成功成交，订单ID: {order_id}")
else:
    print("订单未能成交")
```

## 完整使用示例

```python
import logging
from service.FutuWrapper import FutuWrapper, MarketType
from futu import TrdSide, TrdEnv

# 配置日志
logging.basicConfig(level=logging.INFO)

# 创建 FutuWrapper 实例
wrapper = FutuWrapper(
    market=MarketType.CN,  # A股市场
    host="127.0.0.1",
    port=11111,
    trd_env=TrdEnv.SIMULATE,  # 模拟交易环境
    logger=logging.getLogger(__name__)
)

# 连接
if wrapper.connect():
    try:
        # 1. 计算 VWAP 偏离度
        code = "000001"
        vwap_data = wrapper.calculate_realtime_vwap(code)
        
        if vwap_data and vwap_data.price_deviation < 0:
            # 价格低于 VWAP，加速下单
            print(f"{code} 价格低于 VWAP，执行买入")
            
            # 2. 被动挂单
            order_id = wrapper.place_passive_order(
                code=code,
                qty=100,
                side=TrdSide.BUY
            )
            
            if order_id:
                print(f"订单成交: {order_id}")
        
        # 3. 查询持仓
        positions = wrapper.get_positions()
        print(f"当前持仓数量: {len(positions)}")
        
        # 4. 查询账户信息
        account_info = wrapper.get_account_info()
        if account_info:
            print(f"总资产: {account_info['total_assets']:.2f}")
            print(f"可用资金: {account_info['power']:.2f}")
            
    finally:
        wrapper.disconnect()
```

## 上下文管理器使用

```python
with FutuWrapper(market=MarketType.CN) as wrapper:
    vwap_data = wrapper.calculate_realtime_vwap("000001")
    # 自动断开连接
```

## API 方法列表

### 连接管理
- `connect() -> bool`: 连接到富途 OpenD 服务
- `disconnect()`: 断开连接
- `reconnect() -> bool`: 重连

### 市场数据查询
- `get_market_snapshot(codes: List[str]) -> Dict[str, Dict]`: 获取市场快照
- `get_order_book(code: str) -> Optional[Dict]`: 获取订单簿
- `get_cur_kline(code: str, ktype: str, count: int) -> Optional[pd.DataFrame]`: 获取 K 线数据
- `get_rt_ticker(code: str) -> Optional[pd.DataFrame]`: 获取实时逐笔数据

### VWAP 计算
- `calculate_realtime_vwap(code: str) -> Optional[VWAPData]`: 计算实时 VWAP
- `get_vwap_deviation(code: str) -> Optional[float]`: 获取 VWAP 偏离度

### 持仓查询
- `get_positions() -> pd.DataFrame`: 查询持仓
- `get_account_info() -> Optional[Dict]`: 查询账户信息

### 订单管理
- `place_order(code, price, qty, side, order_type) -> Optional[str]`: 下单
- `cancel_order(order_id: str) -> bool`: 撤单
- `query_order_status(order_id: str) -> Optional[OrderStatus]`: 查询订单状态
- `update_pending_orders()`: 更新待处理订单状态
- `place_passive_order(code, qty, side, max_retries) -> Optional[str]`: 被动挂单

## 注意事项

1. **OpenD 服务**：使用前需要确保富途 OpenD 服务正在运行（默认地址：127.0.0.1:11111）

2. **市场类型**：
   - `MarketType.HK`: 港股市场
   - `MarketType.US`: 美股市场
   - `MarketType.CN`: A股市场（使用 OpenSecTradeContext）

3. **交易环境**：
   - `TrdEnv.SIMULATE`: 模拟交易（不需要交易密码）
   - `TrdEnv.REAL`: 实盘交易（需要交易密码解锁）

4. **订单超时**：默认订单超时时间为30秒，可以通过 `order_timeout` 属性修改

5. **错误处理**：所有方法都包含错误处理和日志记录，建议在生产环境中配置适当的日志级别

## 依赖要求

```bash
pip install futu-api pandas
```

## 下一步

接下来需要实现：
- `Config.py`: 配置文件管理
- `DataLoader.py`: CSV 数据加载
- `ExecutionEngine.py`: 核心执行引擎（VWAP 增强型 TWAP 算法）
- `Main.py`: 主程序（定时扫描和循环执行）
