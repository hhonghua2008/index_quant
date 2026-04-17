# Evaluator 模块说明

## 概述

Evaluator 模块负责模型评估的核心逻辑，包括前向推理、指标计算、结果汇总等。本模块提供了不同复杂度的评估器实现，从简单的通用评估器到支持分布式同步的高级评估器。

## Evaluator 继承关系

```
EvaluatorBase
    ├── SimpleEvaluator
    └── MiniEvaluator
            └── StockEvaluator
                    └── SyncStockEvaluator
```

---

## Evaluator 类型详解

### SimpleEvaluator

**位置**: `atom/evaluator/simple_evaluator.py`

**特点**:
- 基础的评估器实现
- 适合通用机器学习任务
- 数据会被 flatten，丢失时间结构

**核心组件**:
- `SimpleTracer`: 基础追踪器，数据 flatten
- `ProcessorBase`: 基础数据处理器

**关键方法**:
```python
def _step(self, inputs):
    label = get_labels(self.ctx, inputs.samples)
    pred = self.model(inputs.samples)
    loss = self.loss_func(pred, label)
    return Argument(pred=pred, target=label, mask=inputs.mask, loss=loss)

def __call__(self, loader=None, epoch=None):
    # ...
    return self.tracer.summary(RunnerConst.EVAL_SUMMARY.value)
    # 注意：没有传递 num_days，数据会被 flatten
```

**数据流**:
```
输入 → ProcessorBase → 模型推理 → SimpleTracer → flatten → 指标计算
```

**适用场景**:
- ✅ 通用机器学习任务
- ✅ 不需要时间结构的指标（如 IC）
- ✅ 简单的回归/分类评估

---

### MiniEvaluator

**位置**: `atom/evaluator/mini_evaluator.py`

**特点**:
- 中间基类，为股票场景设计
- 使用 `StockTracer`，保留时间维度
- 包含股票专用的处理器

**核心组件**:
- `StockTracer`: 股票追踪器，保留时间维度
- `StockPreProcessor`: 股票数据预处理器
- `StockAfterProcessor`: 股票数据后处理器

**关键方法**:
```python
def _step(self, inputs):
    label = get_labels(self.ctx, inputs.samples)
    inputs.pred = self.model(inputs.samples)
    inputs = self.afterprocessor(inputs)  # 后处理
    loss = self.loss_func(inputs.pred, label, inputs.mask)
    return Argument(...)

def __call__(self, loader=None, epoch=None):
    # ...
    # 从 dataset 获取 num_days 并传递给 tracer.summary
    num_days = loader.dataset.num_valid_days
    return self.tracer.summary(RunnerConst.EVAL_SUMMARY.value, num_days)
    # 传递 num_days，保留时间维度 [Days, Stocks]
    # 这样 PearsonCorrelationAll 可以计算每日 IC 后平均
```

**数据流**:
```
输入 → StockPreProcessor → 模型推理 → StockAfterProcessor → StockTracer → [Days, Stocks] → 指标计算
```

**适用场景**:
- ✅ 股票交易场景评估
- ✅ 需要时间结构的指标（如 IR）
- ✅ 单机评估

---

### StockEvaluator

**位置**: `atom/evaluator/stock_evaluator.py`

**特点**:
- 继承自 `MiniEvaluator`
- 智能模型加载（优先使用 EMA 模型）
- 使用 `FretAfterProcessor`

**核心组件**:
- 继承 `MiniEvaluator` 的所有组件
- `FretAfterProcessor`: 覆盖基类的 `StockAfterProcessor`
- EMA 模型支持

**关键特性**:

1. **智能模型加载**
   ```python
   def get_model(self, ctx, model):
       if model is None or mode == 'predict':
           # 从 checkpoint 加载
           snapshot = checkpoint.load(model, ema_model=ema_model)
           if 'ema_model' in snapshot:
               return model
           else:
               return ema_model.model  # 优先使用 EMA 模型
   ```

2. **FretAfterProcessor**
   ```python
   self.afterprocessor = FretAfterProcessor(ctx)  # 覆盖基类
   ```

**适用场景**:
- ✅ 股票交易场景评估
- ✅ 需要使用 EMA 模型
- ✅ 单机评估
- ✅ 需要 FretAfterProcessor 后处理

---

### SyncStockEvaluator

**位置**: `atom/evaluator/sync_stock_evaluator.py`

**特点**:
- 继承自 `StockEvaluator`
- 支持分布式评估（多 GPU/多进程）
- 使用 `SyncStockTracer` 同步数据

**核心组件**:
- 继承 `StockEvaluator` 的所有组件
- `SyncStockTracer`: 分布式同步追踪器

**关键特性**:

1. **分布式数据同步**
   ```python
   def __call__(self, loader=None, epoch=None, prefix=None):
       output.loader = loader  # 传递 loader 给 tracer
       self.tracer.update(output)
       # SyncStockTracer 会使用 all_reduce 同步数据
   ```

2. **SyncStockTracer 的 all_reduce**
   ```python
   def all_reduce(self, y_pred, y_true, y_mask, num_days):
       # 从多个进程收集数据
       global_data = torch.zeros(...)
       torch.distributed.all_reduce(global_data)  # 同步
       # 重新组织成 [num_days, stocks] 格式
       return Argument(...)
   ```

**适用场景**:
- ✅ 股票交易场景评估
- ✅ 多 GPU/多进程分布式评估
- ✅ 大规模数据集评估
- ✅ 需要使用 EMA 模型

---

## 详细对比表

| 特性 | SimpleEvaluator | MiniEvaluator | StockEvaluator | SyncStockEvaluator |
|------|----------------|---------------|----------------|-------------------|
| **继承关系** | EvaluatorBase | EvaluatorBase | MiniEvaluator | StockEvaluator |
| **Tracer** | SimpleTracer | StockTracer | StockTracer | SyncStockTracer |
| **数据维度** | Flatten [N] | 保留时间 [Days, Stocks] | 保留时间 [Days, Stocks] | 保留时间+同步 |
| **Preprocessor** | ProcessorBase | StockPreProcessor | StockPreProcessor | StockPreProcessor |
| **Afterprocessor** | ❌ | StockAfterProcessor | FretAfterProcessor | FretAfterProcessor |
| **EMA 模型支持** | ❌ | ❌ | ✅ | ✅ |
| **分布式支持** | ❌ | ❌ | ❌ | ✅ all_reduce |
| **num_days 参数** | ❌ | ✅ | ✅ | ✅ |
| **适用场景** | 通用 | 股票（单机） | 股票（单机） | 股票（分布式） |

---

## 数据维度处理对比

### SimpleEvaluator
```python
# 输入: [batch1, stocks], [batch2, stocks], ...
# SimpleTracer.summary():
y_pred = torch.cat([...]).flatten()  # [Total_Samples]
# 结果: 所有样本被 flatten，丢失时间结构
```

### MiniEvaluator / StockEvaluator
```python
# 输入: [batch1, stocks], [batch2, stocks], ...
# StockTracer.get_result():
if num_days is not None:
    # 如果提供了 num_days，训练和评估都保留时间维度
    y_pred = y_pred.reshape([num_days, -1])  # [Days, Stocks]
elif self.is_training:
    # 训练时如果没有 num_days，flatten（向后兼容）
    y_pred = y_pred.flatten()
else:
    # 评估时必须提供 num_days
    assert num_days is not None
# 结果: 评估时保留时间维度，训练时如果提供 num_days 也保留时间维度
# 这样 PearsonCorrelationAll 可以计算每日 IC 后平均
```

### SyncStockEvaluator
```python
# 输入: 多个进程的数据
# SyncStockTracer.all_reduce():
torch.distributed.all_reduce(global_data)  # 同步所有进程
y_pred = global_data.reshape([num_days, -1])  # [Days, Stocks]
# 结果: 分布式同步后保留时间维度
```

---

## 使用建议

### 选择 SimpleEvaluator 当：
- ✅ 通用机器学习任务
- ✅ 不需要时间结构的指标（如 IC）
- ✅ 简单的回归/分类评估
- ✅ 单机评估

### 选择 MiniEvaluator 当：
- ✅ 股票交易场景
- ✅ 需要时间结构的指标（如 IR）
- ✅ 单机评估
- ✅ 不需要 EMA 模型

### 选择 StockEvaluator 当：
- ✅ 股票交易场景
- ✅ 需要使用 EMA 模型
- ✅ 需要 FretAfterProcessor
- ✅ 单机评估

### 选择 SyncStockEvaluator 当：
- ✅ 股票交易场景
- ✅ 多 GPU/多进程分布式评估
- ✅ 大规模数据集评估
- ✅ 需要使用 EMA 模型

---

## 代码示例

### SimpleEvaluator 使用示例
```python
from atom.evaluator.simple_evaluator import SimpleEvaluator

evaluator = SimpleEvaluator(ctx, model, loss_func)
results = evaluator(eval_loader, epoch=1)
# results: {'IC': 0.17, 'Loss': 0.5, ...}
```

### StockEvaluator 使用示例
```python
from atom.evaluator.stock_evaluator import StockEvaluator

evaluator = StockEvaluator(ctx, model=None, loss_func=loss_func)
# model=None 时会自动从 checkpoint 加载，优先使用 EMA 模型
results = evaluator(eval_loader, epoch=1)
# results: {'IR': 0.5, 'LongIC': 0.2, ...}
```

### SyncStockEvaluator 使用示例
```python
from atom.evaluator.sync_stock_evaluator import SyncStockEvaluator

evaluator = SyncStockEvaluator(ctx, model=None, loss_func=loss_func)
results = evaluator(eval_loader, epoch=1, prefix='EVAL')
# 自动同步多个进程的数据，然后计算指标
```

---

## 关键区别总结

### 1. 数据维度处理
- **SimpleEvaluator**: 总是 flatten，丢失时间结构
- **其他 Evaluator**: 评估时保留时间维度 `[Days, Stocks]`

### 2. Tracer 选择
- **SimpleEvaluator**: `SimpleTracer`（flatten）
- **MiniEvaluator/StockEvaluator**: `StockTracer`（保留时间）
- **SyncStockEvaluator**: `SyncStockTracer`（分布式同步）

### 3. Processor 选择
- **SimpleEvaluator**: `ProcessorBase`（通用）
- **其他**: `StockPreProcessor` + `StockAfterProcessor`/`FretAfterProcessor`（股票专用）

### 4. EMA 模型支持
- **SimpleEvaluator/MiniEvaluator**: ❌
- **StockEvaluator/SyncStockEvaluator**: ✅ 优先使用 EMA 模型

### 5. 分布式支持
- **SimpleEvaluator/MiniEvaluator/StockEvaluator**: ❌
- **SyncStockEvaluator**: ✅ `all_reduce` 同步

---

## 注意事项

1. **时间结构**: 如果需要计算 IR 等需要时间结构的指标，必须使用 `MiniEvaluator` 或更高层的 Evaluator
2. **EMA 模型**: `StockEvaluator` 和 `SyncStockEvaluator` 会自动从 checkpoint 加载 EMA 模型
3. **分布式评估**: `SyncStockEvaluator` 需要确保数据加载器支持分布式采样
4. **num_days**: `MiniEvaluator` 及以上需要 `loader.dataset.num_valid_days` 属性

---

## 扩展阅读

- [Tracer 模块说明](../tracer/README.md)
- [Trainer 模块说明](../trainer/README.md)
- [Processor 模块说明](../processor/README.md)
