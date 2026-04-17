# Trainer 模块说明

## 概述

Trainer 模块负责模型训练的核心逻辑，包括前向传播、反向传播、优化器更新等。本模块提供了不同复杂度的训练器实现，从简单的通用训练器到专门针对股票交易场景的高级训练器。

## Trainer 类型对比

### SimpleTrainer

**位置**: `atom/trainer/simple_trainer.py`

**特点**:
- 基础的训练器实现
- 适合通用机器学习任务
- 代码简洁，易于理解

**核心组件**:
- `SimpleTracer`: 基础的追踪器，数据会被 flatten
- `SimpleEvaluator`: 基础评估器
- `ProcessorBase`: 基础数据处理器
- `StockCheckPoint`: 检查点管理器

**关键方法**:
```python
def _step(self, inputs):
    label = get_labels(self.ctx, inputs.samples)
    pred = self.model(inputs.samples)
    loss = self.loss_func(pred, label, inputs.mask)
    loss.backward()  # 直接反向传播
    self.optim.step()
    self.optim.zero_grad()
```

**适用场景**:
- 简单的回归/分类任务
- 不需要复杂训练技巧的场景
- 快速原型开发

---

### StockTrainer

**位置**: `atom/trainer/stock_trainer.py`

**特点**:
- 专门为股票交易场景设计的高级训练器
- 包含多种训练优化技术
- 支持分布式训练

**核心组件**:
- `StockTracer`: 股票专用追踪器，保留时间维度
- `TimeTracer`: 时间性能追踪器
- `EMAModel`: 指数移动平均模型
- `GeneralScaler`: 梯度缩放器（混合精度训练）
- `StockPreProcessor`: 股票数据预处理器
- `FretAfterProcessor`: 后处理器
- `LR Scheduler`: 学习率调度器

**关键特性**:

1. **EMA 模型支持**
   ```python
   self.ema_model = EMAModel(ctx, model)
   self.ema_model.update(self.model)  # 每个 step 更新
   ```

2. **梯度缩放（混合精度训练）**
   ```python
   with self.grad_scaler.context():
       loss = self.loss_func(...)
   self.grad_scaler.scale(loss / n_shares).backward()
   self.grad_scaler.step(self.optim)
   ```

3. **分布式训练优化**
   ```python
   sync_ctx = nullcontext if is_need_sync else self.model.no_sync
   with sync_ctx():
       output = self._calculate(inputs, num_iter_in_this_sync)
   ```

4. **时间性能追踪**
   ```python
   self.time_tracer.update('forward')
   self.time_tracer.update('backward')
   self.time_tracer.to_csv()  # 导出性能数据
   ```

**关键方法**:
```python
def _calculate(self, inputs, n_shares=1.0):
    with self.grad_scaler.context():
        inputs.pred = self.model(inputs.samples)
        inputs = self.afterprocessor(inputs)  # 后处理
        loss = self.loss_func(...)
    self.grad_scaler.scale(loss / n_shares).backward()

def _update(self):
    self.grad_scaler.step(self.optim)
    self.ema_model.update(self.model)  # 更新 EMA

def __call__(self, loader=None):
    # ...
    # 获取 num_days 并传递给 tracer.summary，保留 2D 结构
    train_num_days = loader.dataset.num_valid_days if hasattr(loader.dataset, 'num_valid_days') else None
    self.tracer.summary(RunnerConst.TRAIN_SUMMARY.value, num_days=train_num_days)
    # 这样 PearsonCorrelationAll 等指标可以计算每日 IC 后平均
```

**适用场景**:
- 股票交易模型训练
- 需要 EMA 模型平滑的场景
- 大规模分布式训练
- 需要性能分析的场景

---

## 详细对比表

| 特性 | SimpleTrainer | StockTrainer |
|------|--------------|--------------|
| **复杂度** | 简单 | 复杂 |
| **适用场景** | 通用 ML | 股票交易 |
| **Tracer** | SimpleTracer | StockTracer |
| **数据维度处理** | Flatten | 保留时间维度 |
| **EMA 模型** | ❌ | ✅ |
| **梯度缩放** | ❌ | ✅ |
| **混合精度训练** | ❌ | ✅ |
| **时间性能追踪** | ❌ | ✅ TimeTracer |
| **学习率调度** | ❌ | ✅ |
| **分布式优化** | ❌ | ✅ sync_per_n_batch |
| **Preprocessor** | ProcessorBase | StockPreProcessor |
| **Afterprocessor** | ❌ | ✅ FretAfterProcessor |
| **测试集评估** | ❌ | ✅ |
| **Checkpoint 内容** | 基础 | EMA、LR scheduler 等 |

---

## 使用建议

### 选择 SimpleTrainer 当：
- ✅ 简单的回归/分类任务
- ✅ 不需要 EMA 模型
- ✅ 单机训练
- ✅ 快速原型开发
- ✅ 不需要复杂的训练技巧

### 选择 StockTrainer 当：
- ✅ 股票交易模型训练
- ✅ 需要 EMA 模型平滑预测
- ✅ 大规模分布式训练
- ✅ 需要混合精度训练
- ✅ 需要性能分析和优化
- ✅ 需要学习率调度

---

## 代码示例

### SimpleTrainer 使用示例
```python
from atom.trainer.simple_trainer import SimpleTrainer

trainer = SimpleTrainer(ctx, model, loss_func, optim)
trainer(loader)  # 开始训练
```

### StockTrainer 使用示例
```python
from atom.trainer.stock_trainer import StockTrainer

trainer = StockTrainer(ctx, model, loss_func, optim)
trainer(loader)  # 开始训练，自动支持 EMA、梯度缩放等
```

---

## 注意事项

1. **数据格式**: `StockTrainer` 需要股票数据格式，使用 `StockPreProcessor` 和 `FretAfterProcessor`
2. **分布式训练**: `StockTrainer` 支持 `sync_per_n_batch` 配置，可以优化分布式训练性能
3. **EMA 模型**: `StockTrainer` 会自动维护 EMA 模型，评估时优先使用 EMA 模型
4. **性能追踪**: `StockTrainer` 会记录各个阶段的耗时，可用于性能优化
5. **时间维度保留**: `StockTrainer` 在训练时会从 dataset 获取 `num_valid_days` 并传递给 `StockTracer.summary()`，这样可以保留 2D 数据结构 `[Days, Stocks]`，使得 `PearsonCorrelationAll` 等指标可以计算每日 IC 后平均，而不是将所有数据 flatten 后计算单个 IC

---

## 扩展阅读

- [Tracer 模块说明](../tracer/README.md)
- [Evaluator 模块说明](../evaluator/README.md)
- [Processor 模块说明](../processor/README.md)
