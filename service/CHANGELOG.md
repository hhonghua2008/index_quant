# 更新日志

## 2026-01-28 - 新增防护逻辑

### 1. 最小交易单位对齐 ✅

**实现位置**: `OrderPlanner.py` - `calculate_window_orders()` 方法

**功能说明**:
- 所有买入股数必须**向下取整**为100的倍数（A股最小交易单位）
- 不满100股的份额自动累加到下一个窗口
- 确保每个窗口的订单都符合交易规则

**实现逻辑**:
```python
# 向下取整为lot_size的倍数
window_shares = int(np.floor(window_shares_float / lot_size) * lot_size)

# 计算余数（不满100股的部分）
remainder = window_shares_float - window_shares

# 余数累加到下一个窗口
accumulated_remainder += remainder
```

**示例**:
- 总买入量：850股
- 8个窗口平均分配：106.25股/窗口
- 窗口0：向下取整 = 100股，余数6.25股 → 累加到窗口1
- 窗口1：106.25 + 6.25 = 112.5股，向下取整 = 100股，余数12.5股 → 累加到窗口2
- ...以此类推

### 2. 超时撤单重发 ✅

**实现位置**: `MainLoop.py` - `_place_order_with_timeout()` 方法

**功能说明**:
- 如果发出的限价单**60秒内未成交**，自动撤单
- 根据当前最新Price和VWAP重新计算挂单价格
- 最多重试3次，确保订单能够及时成交

**配置参数**:
```yaml
trading:
  order_timeout_seconds: 60  # 订单超时时间（秒）
```

**实现逻辑**:
1. 下单后监控订单状态，每5秒检查一次
2. 如果60秒内未成交，调用 `cancel_order()` 撤单
3. 重新获取最新价格和VWAP，计算新的挂单价格
4. 重新下单，最多重试3次

**日志记录**:
- 订单超时撤单会记录状态为 `CANCELLED_TIMEOUT`
- 记录撤单时的价格和VWAP，便于分析

### 3. 滑点监控 ✅

**实现位置**: 
- `MainLoop.py` - `TradeLogger.log_trade()` 方法
- `MainLoop.py` - `_execute_stock_order()` 和 `_place_order_with_timeout()` 方法

**功能说明**:
- 在Trade_Log中增加 `Slippage` 字段
- 计算公式：`(成交价 / 触发买入时的VWAP) - 1`
- 用于统计算法效果，评估交易执行质量

**实现逻辑**:
1. 在触发买入时记录 `trigger_vwap`（触发买入时的VWAP）
2. 订单成交后，计算滑点：`slippage = (成交价 / trigger_vwap) - 1`
3. 记录到Trade_Log的 `slippage` 字段

**Trade_Log新增字段**:
- `trigger_vwap`: 触发买入时的VWAP
- `slippage`: 滑点，计算公式为 `(成交价 / 触发买入时的VWAP) - 1`

**示例**:
- 触发买入时VWAP：10.00元
- 成交价格：10.05元
- 滑点 = (10.05 / 10.00) - 1 = 0.005 = 0.5%

### 配置更新

在 `config.yaml.example` 中新增配置项：
```yaml
trading:
  order_timeout_seconds: 60  # 订单超时时间（秒）
```

## 代码变更摘要

### 修改的文件

1. **OrderPlanner.py**
   - 修改 `calculate_window_orders()` 方法
   - 改为向下取整，实现余数累加逻辑

2. **MainLoop.py**
   - 新增 `_place_order_with_timeout()` 方法
   - 修改 `_execute_stock_order()` 方法，传递 `trigger_vwap`
   - 修改 `TradeLogger.log_trade()` 方法，增加 `slippage` 字段

3. **Config.py**
   - 新增 `order_timeout_seconds` 配置项

4. **config.yaml.example**
   - 新增 `order_timeout_seconds` 配置示例

5. **README.md**
   - 更新文档，说明新增的防护逻辑

## 测试建议

1. **最小交易单位对齐测试**:
   - 测试总买入量为非100倍数的情况
   - 验证余数是否正确累加到后续窗口

2. **超时撤单重发测试**:
   - 模拟订单60秒未成交的情况
   - 验证是否自动撤单并重新下单

3. **滑点监控测试**:
   - 验证Trade_Log中是否正确记录 `trigger_vwap` 和 `slippage`
   - 验证滑点计算公式是否正确

## 注意事项

1. **订单状态查询**: 需要确保富途API的订单状态查询功能正常
2. **成交价格获取**: 当前使用挂单价格作为成交价格，实际应该从订单详情获取真实成交价格
3. **滑点计算**: 滑点为正值表示成交价高于触发VWAP，负值表示成交价低于触发VWAP
