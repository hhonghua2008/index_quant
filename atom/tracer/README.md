# Tracer 模块说明

## 概述

Tracer 模块负责训练/评估过程中的数据追踪、指标计算和结果汇总。本模块提供了不同复杂度的追踪器实现，从简单的通用追踪器到支持分布式同步的高级追踪器。

## Tracer 继承关系

```
TracerBase
    ├── SimpleTracer
    └── StockTracer
            └── SyncStockTracer
```

---

## Tracer 类型详解

### SimpleTracer

**位置**: `atom/tracer/simple_tracer.py`

**特点**:
- 基础的追踪器实现
- 适合通用机器学习任务
- 数据会被 flatten，丢失时间结构

**核心功能**:
- 累积每个 batch 的预测、标签、mask
- 计算指标（IC 类指标）
- 导出结果

**关键方法**:

1. **update**: 累积数据
   ```python
   def update(self, output):
       self.cached_content['pred'].append(value)
       self.cached_content['target'].append(value)
       self.cached_content['mask'].append(value)
   ```

2. **summary**: 计算指标
   ```python
   def summary(self, prefix=None):
       y_pred = torch.cat(self.cached_content['pred']).flatten()  # ❌ Flatten
       y_true = torch.cat(self.cached_content['target']).flatten()
       y_mask = torch.cat(self.cached_content['mask']).flatten()
       # 所有指标接收 1D 输入
       summary.update({
           name: func.calculate(y_pred, y_true, sample_weight=y_mask)
           for name, func in self.metrics.items()
       })
   ```

**数据流**:
```
Batch 1: [32, stocks] → append
Batch 2: [64, stocks] → append
Batch 3: [16, stocks] → append
↓
torch.cat() → [112, stocks]
↓
flatten() → [112*stocks]  # ❌ 丢失时间结构
↓
指标计算（IC 类可以工作，IR 不能）
```

**适用场景**:
- ✅ 通用机器学习任务
- ✅ 不需要时间结构的指标（如 IC）
- ✅ 简单的回归/分类任务

---

### StockTracer

**位置**: `atom/tracer/stock_tracer.py`

**特点**:
- 继承自 `SimpleTracer`
- 专门为股票交易场景设计
- **关键改进**: 评估时保留时间维度

**核心功能**:
- 继承 `SimpleTracer` 的所有功能
- 训练/评估阶段区分
- 评估时保留时间维度 `[Days, Stocks]`
- TensorBoard 支持
- 多目标支持

**关键方法**:

1. **update**: 只取最后一个时间步
   ```python
   def update(self, output):
       if key in ['pred', 'mask', 'target']:
           self.cached_content[key].append(value[..., -1:])  # 只取最后时间步
   ```

2. **get_result**: 智能维度处理
   ```python
   def get_result(self, num_days=None):
       y_pred = torch.cat(self.cached_content['pred'])
       y_true = torch.cat(self.cached_content['target'])
       y_mask = torch.cat(self.cached_content['mask'])
       
       # 如果提供了 num_days，保留时间维度（训练和评估都支持）
       if num_days is not None:
           y_pred = y_pred.reshape([num_days, -1])  # [Days, Stocks]
           y_true = y_true.reshape([num_days, -1])
           y_mask = y_mask.reshape([num_days, -1])
       elif self.is_training:
           # 训练时如果没有 num_days，flatten（向后兼容）
           y_pred = y_pred.flatten()
           y_true = y_true.flatten()
           y_mask = y_mask.flatten()
       else:
           # 评估时必须提供 num_days
           assert num_days is not None, "in eval phase num_days is required"
           y_pred = y_pred.reshape([num_days, -1])
       return Argument({"y_pred": y_pred, "y_true": y_true, "y_mask": y_mask})
   ```

3. **summary**: 使用 get_result
   ```python
   def summary(self, prefix, num_days=None):
       results = self.get_result(num_days)  # 智能处理维度
       y_pred = results.y_pred  # 训练时 [N]，评估时 [Days, Stocks]
       # ...
   ```

**数据流（训练时，无 num_days）**:
```
Batch 1: [32, stocks] → append
Batch 2: [64, stocks] → append
↓
torch.cat() → [96, stocks]
↓
flatten() → [96*stocks]  # 如果没有 num_days，flatten（向后兼容）
↓
指标计算
```

**数据流（训练时，有 num_days）**:
```
Batch 1: [32, stocks] → append
Batch 2: [64, stocks] → append
↓
torch.cat() → [96, stocks]
↓
reshape([num_days, -1]) → [Days, Stocks]  # ✅ 保留时间维度
↓
指标计算（PearsonCorrelationAll 计算每日 IC 后平均）
```

**数据流（评估时）**:
```
Batch 1: [32, stocks] → append
Batch 2: [64, stocks] → append
↓
torch.cat() → [96, stocks]
↓
reshape([num_days, -1]) → [Days, Stocks]  # ✅ 保留时间维度
↓
指标计算（IR、PearsonCorrelationAll 等可以工作）
```

**额外功能**:
- TensorBoard 写入
- 训练/评估前缀区分
- 多目标支持（num_targets）

**适用场景**:
- ✅ 股票交易场景
- ✅ 需要时间结构的指标（如 IR）
- ✅ 需要区分训练/评估阶段
- ✅ 需要 TensorBoard 可视化

---

### SyncStockTracer

**位置**: `atom/tracer/sync_stock_tracer.py`

**特点**:
- 继承自 `StockTracer`
- 支持分布式评估（多 GPU/多进程）
- 使用 `all_reduce` 同步数据

**核心功能**:
- 继承 `StockTracer` 的所有功能
- 分布式数据同步
- 多进程数据聚合

**关键方法**:

1. **update**: 验证分布式一致性
   ```python
   def update(self, output):
       # 验证所有进程的数据一致性
       assert self.rank == output.loader.sampler.rank
       assert self.num_of_all_samples == len(output.loader.dataset)
       super().update(output)
   ```

2. **all_reduce**: 同步所有进程的数据
   ```python
   def all_reduce(self, y_pred, y_true, y_mask, num_days):
       # 创建全局数据容器
       global_data = torch.zeros(
           (self.group_size, num_of_all_samples * size_of_each_sample, ...),
           device=self.device
       )
       
       # 将当前进程的数据放入对应位置
       global_data[self.rank % self.group_size, start_idx:end_idx] = this_data
       
       # 同步所有进程的数据
       torch.distributed.all_reduce(global_data)
       
       # 提取同步后的数据
       global_data = global_data[self.rank % self.group_size].cpu()
       
       # 重新组织成 [num_days, stocks] 格式
       y_pred = global_data.reshape([num_days, -1])
       return Argument(...)
   ```

3. **get_result**: 调用 all_reduce
   ```python
   def get_result(self, num_days):
       y_pred = torch.cat(self.cached_content['pred'])
       y_true = torch.cat(self.cached_content['target'])
       y_mask = torch.cat(self.cached_content['mask'])
       return self.all_reduce(y_pred, y_true, y_mask, num_days)
   ```

**数据流（分布式）**:
```
进程 0: [1000, stocks] → all_reduce
进程 1: [1000, stocks] → all_reduce
进程 2: [1000, stocks] → all_reduce
↓
torch.distributed.all_reduce()  # 同步
↓
全局数据: [3000, stocks]
↓
reshape([num_days, -1]) → [Days, Stocks]
↓
指标计算（所有进程得到相同结果）
```

**适用场景**:
- ✅ 股票交易场景
- ✅ 多 GPU/多进程分布式评估
- ✅ 大规模数据集评估
- ✅ 需要保证所有进程结果一致

---

## 详细对比表

| 特性 | SimpleTracer | StockTracer | SyncStockTracer |
|------|-------------|-------------|-----------------|
| **继承关系** | TracerBase | SimpleTracer | StockTracer |
| **数据提取** | 完整数据 | `value[..., -1:]` | `value[..., -1:]` |
| **训练阶段** | Flatten | Flatten | Flatten |
| **评估阶段** | Flatten ❌ | Reshape `[Days, Stocks]` ✅ | Reshape + 同步 ✅ |
| **时间结构** | 总是丢失 | 评估时保留 | 评估时保留+同步 |
| **TensorBoard** | ❌ | ✅ | ✅ |
| **训练/评估区分** | ❌ | ✅ | ✅ |
| **多目标支持** | ❌ | ✅ | ✅ |
| **分布式支持** | ❌ | ❌ | ✅ all_reduce |
| **适用场景** | 通用 | 股票（单机） | 股票（分布式） |

---

## 数据维度处理详解

### SimpleTracer: 总是 Flatten

```python
# 输入: 多个 batch
# Batch 1: [32, 100]  (32 samples, 100 stocks)
# Batch 2: [64, 100]
# Batch 3: [16, 100]

# SimpleTracer.summary():
y_pred = torch.cat([batch1, batch2, batch3])  # [112, 100]
y_pred = y_pred.flatten()  # [11200]  ❌ 丢失时间结构

# 结果: 无法区分哪些样本属于同一天
# IR 指标无法计算（需要日收益序列）
```

### StockTracer: 智能处理

```python
# 输入: 多个 batch（每个 batch 是最后时间步）
# Batch 1: [32, 100]
# Batch 2: [64, 100]
# Batch 3: [16, 100]

# StockTracer.get_result():
y_pred = torch.cat([batch1, batch2, batch3])  # [112, 100]

if self.is_training:
    y_pred = y_pred.flatten()  # [11200]  训练时 flatten
else:
    y_pred = y_pred.reshape([num_days, -1])  # [Days, Stocks]  ✅ 评估时保留

# 结果: 
# - 训练时: flatten（大多数指标不需要时间结构）
# - 评估时: 保留时间维度（IR 等指标可以工作）
```

### SyncStockTracer: 分布式同步

```python
# 输入: 多个进程的数据
# 进程 0: [1000, 100]
# 进程 1: [1000, 100]
# 进程 2: [1000, 100]

# SyncStockTracer.all_reduce():
global_data = torch.zeros([3, 3000, 100])
global_data[0, 0:1000] = process0_data
global_data[1, 1000:2000] = process1_data
global_data[2, 2000:3000] = process2_data

torch.distributed.all_reduce(global_data)  # 同步所有进程

y_pred = global_data[rank].reshape([num_days, -1])  # [Days, Stocks]

# 结果: 所有进程得到相同的结果
```

---

## 为什么 SimpleTracer 要 Flatten？

### 原因 1: 统一不同 batch 的数据形状
```python
# Batch 1: [32, 100]  (32 samples, 100 stocks)
# Batch 2: [64, 100]  (64 samples, 100 stocks)
# Batch 3: [16, 100]  (16 samples, 100 stocks)

# cat 后: [112, 100] 或更复杂的形状
# flatten 后: [11200] 统一格式
```

### 原因 2: 大多数指标不需要时间结构
- **PearsonCorrelationAll**: 计算所有样本的相关系数，不需要时间结构 ✅
- **PearsonCorrelation**: 计算所有样本的相关系数（可能过滤方向），不需要时间结构 ✅
- **FlattenIC**: 计算所有样本的 IC，不需要时间结构 ✅
- **IR**: 需要先计算每日组合收益，再计算日收益序列的稳定性 ❌ **需要时间结构**

### 原因 3: 简化指标接口
```python
# 如果指标需要处理各种形状：
# - [batch1, stocks]
# - [batch1, batch2, stocks]  
# - [days, stocks]
# - [days, batch, stocks]
# 实现会变得非常复杂

# flatten 后统一成 [N]，所有指标都能简单处理
```

---

## 使用建议

### 选择 SimpleTracer 当：
- ✅ 通用机器学习任务
- ✅ 不需要时间结构的指标（如 IC）
- ✅ 简单的回归/分类任务
- ✅ 不需要 TensorBoard

### 选择 StockTracer 当：
- ✅ 股票交易场景
- ✅ 需要时间结构的指标（如 IR）
- ✅ 需要区分训练/评估阶段
- ✅ 需要 TensorBoard 可视化
- ✅ 单机评估

### 选择 SyncStockTracer 当：
- ✅ 股票交易场景
- ✅ 多 GPU/多进程分布式评估
- ✅ 大规模数据集评估
- ✅ 需要保证所有进程结果一致

---

## 代码示例

### SimpleTracer 使用示例
```python
from atom.tracer.simple_tracer import SimpleTracer

tracer = SimpleTracer(ctx)
tracer.reset(epoch=1)

for batch in loader:
    output = model_step(batch)
    tracer.update(output)

summary = tracer.summary('TRAIN')
# summary: {'IC': 0.17, 'Loss': 0.5, ...}
# 注意: 数据被 flatten，IR 无法计算
```

### StockTracer 使用示例
```python
from atom.tracer.stock_tracer import StockTracer

tracer = StockTracer(ctx, is_training=True)
tracer.reset(epoch=1)

# 训练阶段
for batch in train_loader:
    output = model_step(batch)
    tracer.update(output)
train_summary = tracer.summary('TRAIN')  # 数据被 flatten

# 评估阶段
tracer = StockTracer(ctx, is_training=False)
tracer.reset(epoch=1)
for batch in eval_loader:
    output = model_step(batch)
    tracer.update(output)
eval_summary = tracer.summary('EVAL', num_days=100)  # 数据保留 [100, Stocks]
# eval_summary: {'IR': 0.5, 'LongIC': 0.2, ...}  # IR 可以计算
```

### SyncStockTracer 使用示例
```python
from atom.tracer.sync_stock_tracer import SyncStockTracer

tracer = SyncStockTracer(ctx, is_training=False)
tracer.reset(epoch=1)

for batch in eval_loader:
    output = model_step(batch)
    output.loader = eval_loader  # 传递 loader
    tracer.update(output)

summary = tracer.summary('EVAL', num_days=100)
# 自动同步所有进程的数据，然后计算指标
```

---

## 关键区别总结

### 1. 数据维度处理
- **SimpleTracer**: 总是 flatten，丢失时间结构
- **StockTracer**: 训练时 flatten，评估时保留时间维度
- **SyncStockTracer**: 评估时保留时间维度 + 分布式同步

### 2. 数据提取
- **SimpleTracer**: 保存完整数据
- **StockTracer/SyncStockTracer**: 只取最后一个时间步 `value[..., -1:]`

### 3. 时间结构支持
- **SimpleTracer**: ❌ 不支持（IR 无法计算）
- **StockTracer**: ✅ 评估时支持（IR 可以计算）
- **SyncStockTracer**: ✅ 评估时支持 + 分布式同步

### 4. 分布式支持
- **SimpleTracer/StockTracer**: ❌
- **SyncStockTracer**: ✅ `all_reduce` 同步

---

## 注意事项

1. **时间结构**: 如果需要计算 IR 等需要时间结构的指标，必须使用 `StockTracer` 或 `SyncStockTracer`，并在评估时传递 `num_days` 参数
2. **数据提取**: `StockTracer` 只保存最后一个时间步的数据，适用于时间序列预测的最终预测值
3. **分布式评估**: `SyncStockTracer` 需要确保数据加载器支持分布式采样，并且需要传递 `loader` 给 `update` 方法
4. **num_days**: `StockTracer` 和 `SyncStockTracer` 在评估时需要 `num_days` 参数来 reshape 数据

---

## 扩展阅读

- [Trainer 模块说明](../trainer/README.md)
- [Evaluator 模块说明](../evaluator/README.md)
- [Metrics 模块说明](../metrics/core.py)
