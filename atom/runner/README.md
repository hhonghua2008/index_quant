# Runner 模块说明

## 概述

Runner 模块是整个训练/评估流程的入口和协调者，负责初始化上下文、创建组件（Trainer、Evaluator、Tracer等）、协调训练和评估流程。本模块提供了不同复杂度的运行器实现，从简单的固定组件运行器到灵活的配置驱动运行器。

## Runner 继承关系

```
RunnerBase (抽象基类)
    ├── SimpleRunner
    └── GeneralRunner
```

---

## Runner 类型详解

### RunnerBase

**位置**: `atom/runner/base.py`

**特点**:
- 所有 Runner 的抽象基类
- 定义了 Runner 的基本接口

**核心方法**:
```python
@abc.abstractmethod
def run(self, mode: str) -> Any:
    """运行指定模式（train/eval/predict/export）"""
    raise NotImplementedError
```

**属性**:
- `is_the_select_device`: 是否是主设备（rank 0）
- `output_dir`: 输出目录

---

### SimpleRunner

**位置**: `atom/runner/simple.py`

**特点**:
- 简单的运行器实现
- **硬编码组件类型**：直接指定使用哪些 Trainer/Evaluator
- 适合快速原型和简单场景

**核心组件（配置优先，有默认值）**:
- **训练**: 优先从配置读取 `main.runner.trainer`，默认 `SimpleTrainer`
- **评估/预测**: 优先从配置读取 `main.runner.evaluator`，默认 `StockEvaluator`
- **导出**: `SimpleEvaluator` + `ModelExporter`

**关键方法**:

1. **train**: 训练模式
   ```python
   def run(self, mode):
       if mode == 'train':
           model = create_model(self.ctx)
           model = distribute(self.ctx, model)
           optim = create_optim(self.ctx, model)
           loss_func = create_loss_func(self.ctx)
           
           # 尝试从配置读取 trainer，否则使用 SimpleTrainer
           trainer = get_trainer_from_config(ctx) or SimpleTrainer(...)
           trainer()
   ```

2. **eval/predict**: 评估/预测模式
   ```python
   elif mode in ['eval', 'predict']:
       loss_func = create_loss_func(self.ctx)
       
       # 尝试从配置读取 evaluator，否则使用 StockEvaluator
       evaluator = get_evaluator_from_config(ctx) or StockEvaluator(...)
       evaluator()
   ```

3. **export**: 导出模式
   ```python
   elif mode == 'export':
       evaluator = SimpleEvaluator(self.ctx, None, None)
       exporter = get_model_exporter(self.ctx)
       exporter.execute(evaluator.model)
   ```

**配置依赖**:
- ✅ **支持从配置读取 runner.trainer/evaluator**（优先使用配置）
- ✅ 如果配置未指定，使用默认组件类型
- ✅ 仍然需要其他配置（model、optimizer、loss 等）

**配置示例**:
```yaml
main:
  runner:
    trainer: StockTrainer      # 可选，默认 SimpleTrainer
    evaluator: StockEvaluator  # 可选，默认 StockEvaluator
```

**适用场景**:
- ✅ 快速原型开发
- ✅ 简单固定的训练流程
- ✅ 不需要灵活切换组件
- ✅ 代码简单易懂

**限制**:
- ⚠️ 虽然支持从配置读取组件类型，但默认值固定，不够灵活
- ⚠️ 导出模式仍使用硬编码的 `SimpleEvaluator`

---

### GeneralRunner

**位置**: `atom/runner/general.py`

**特点**:
- **配置驱动的运行器**
- **灵活组件创建**：通过配置动态创建 Trainer/Evaluator/Tracer 等
- 适合生产环境和复杂场景

**核心组件（配置驱动）**:
- 使用 `engine.py` 中的工厂函数创建组件
- `create_trainer()`: 从配置读取 trainer 类型
- `create_evaluator()`: 从配置读取 evaluator 类型
- `create_tracer()`: 从配置读取 tracer 类型
- `create_processor()`: 从配置读取 processor 类型
- `create_checkpoint()`: 从配置读取 checkpoint 类型

**关键方法**:

1. **train**: 训练模式
   ```python
   def train(self, model):
       model = distribute(self.ctx, model)
       optim = create_optim(self.ctx, model)
       loss_func = create_loss_func(self.ctx)
       
       tracer = create_tracer(self.ctx)  # 从配置创建
       preprocessor = create_processor(self.ctx, RunnerConst.PREPROCESSOR.value)
       checkpoint = create_checkpoint(self.ctx)  # 从配置创建
       
       self.trainer = create_trainer(
           self.ctx, model=model, loss_func=loss_func, optim=optim)
       # 从配置 main.runner.trainer 读取类型，如 "StockTrainer"
       
       return self.trainer()
   ```

2. **eval**: 评估模式
   ```python
   def eval(self, model):
       model = create_model(self.ctx)
       model = distribute(self.ctx, model)
       dl = get_dataloader(self.ctx, mode)
       
       loss_func = create_loss_func(self.ctx)
       loss_func.num_stocks = dl.dataset.num_stocks
       
       evaluator = create_evaluator(self.ctx, model=None, loss_func=loss_func)
       # 从配置 main.runner.evaluator 读取类型，如 "SyncStockEvaluator"
       
       results = evaluator(dl)
       return results
   ```

3. **run**: 统一入口
   ```python
   def run(self, mode):
       model = create_model(self.ctx)
       
       if mode == RunnerConst.TRAIN.value:
           return self.train(model)
       elif mode in [RunnerConst.EVAL.value, RunnerConst.TEST.value, RunnerConst.PREDICT.value]:
           return self.eval(model)
       elif mode == 'export':
           # 导出逻辑
   ```

**配置依赖**:
- ✅ **完全依赖配置中的 runner 配置**
- ✅ 通过 `main.runner.trainer` 指定 Trainer 类型
- ✅ 通过 `main.runner.evaluator` 指定 Evaluator 类型
- ✅ 通过 `main.runner.tracer` 指定 Tracer 类型
- ✅ 通过 `main.runner.preprocessor` 指定 Preprocessor 类型
- ✅ 通过 `main.runner.checkpoint` 指定 Checkpoint 类型

**配置示例**:
```yaml
main:
  runner:
    trainer: StockTrainer      # 可以切换为 SimpleTrainer
    evaluator: SyncStockEvaluator  # 可以切换为 SimpleEvaluator
    tracer: StockTracer        # 可以切换为 SimpleTracer
    preprocessor: StockPreProcessor
    checkpoint: StockCheckPoint
```

**适用场景**:
- ✅ 生产环境
- ✅ 需要灵活切换组件
- ✅ 复杂训练流程
- ✅ 多实验对比（只需修改配置）

**优势**:
- ✅ 高度灵活，可通过配置切换组件
- ✅ 代码复用性好
- ✅ 易于维护和扩展

---

## 工厂函数机制 (engine.py)

`GeneralRunner` 使用 `engine.py` 中的工厂函数来创建组件：

### create_trainer
```python
def create_trainer(ctx, name=RunnerConst.TRAINER.value, **kw):
    trainer_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    # trainer_key = "main.runner.trainer"
    trainer_def = ctx.config.get(trainer_key)
    # 从配置读取，如 "StockTrainer"
    trainer = get_subclass_by_name(TrainerBase, trainer_def)(ctx, **kw)
    return trainer
```

### create_evaluator
```python
def create_evaluator(ctx, name=RunnerConst.EVALUATOR.value, **kw):
    evaluator_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    # evaluator_key = "main.runner.evaluator"
    evaluator_def = ctx.config.get(evaluator_key)
    evaluator = get_subclass_by_name(EvaluatorBase, evaluator_def)(ctx, **kw)
    return evaluator
```

### create_tracer
```python
def create_tracer(ctx, name=RunnerConst.TRACER.value, **kw):
    tracer_key = "{}.{}".format(RunnerConst.RUNNER.value, name)
    # tracer_key = "main.runner.tracer"
    tracer_def = ctx.config.get(tracer_key)
    tracer = get_subclass_by_name(TracerBase, tracer_def)(ctx, **kw)
    return tracer
```

**工作原理**:
1. 从配置读取组件类型名称（字符串）
2. 使用 `get_subclass_by_name` 查找对应的类
3. 实例化并返回

---

## 详细对比表

| 特性 | SimpleRunner | GeneralRunner |
|------|-------------|--------------|
| **组件创建方式** | 配置优先，有默认值 | 配置驱动（工厂函数） |
| **Trainer** | 配置指定（默认 `SimpleTrainer`） | 配置指定（如 `StockTrainer`） |
| **Evaluator** | 配置指定（默认 `StockEvaluator`） | 配置指定（如 `StockEvaluator`） |
| **Evaluator** | 配置指定（默认 `StockEvaluator`） | 配置指定（如 `StockEvaluator`） |
| **Tracer** | 无（由 Trainer/Evaluator 内部创建） | 配置指定（如 `StockTracer`） |
| **灵活性** | ⚠️ 中等（支持配置，有默认值） | ✅ 高（完全配置驱动） |
| **配置依赖** | 部分（支持 trainer/evaluator 配置） | 完全（包括组件类型） |
| **适用场景** | 快速原型、简单场景 | 生产环境、复杂场景 |
| **代码复杂度** | 简单 | 中等 |
| **可维护性** | 中等（配置优先，有默认值） | 高（完全配置驱动） |

---

## 使用示例

### SimpleRunner 使用示例

**命令行**:
```bash
python main_atom.py -c config.yaml --runner=Simple
```

**配置** (config.yaml):
```yaml
main:
  runner:
    trainer: StockTrainer      # 可选，默认 SimpleTrainer
    evaluator: StockEvaluator  # 可选，默认 StockEvaluator
  model:
    type: MLP
  optimizer:
    type: Adam
    lr: 0.001
```

**代码行为**:
- 训练时：总是使用 `SimpleTrainer`
- 评估时：总是使用 `SyncStockEvaluator`
- 无法通过配置切换

---

### GeneralRunner 使用示例

**命令行**:
```bash
python main_atom.py -c config.yaml --runner=General
```

**配置** (config.yaml):
```yaml
main:
  runner:
    trainer: StockTrainer        # 可以切换为 SimpleTrainer
    evaluator: SyncStockEvaluator  # 可以切换为 SimpleEvaluator
    tracer: StockTracer          # 可以切换为 SimpleTracer
    preprocessor: StockPreProcessor
    checkpoint: StockCheckPoint
  
  model:
    type: MLP
  optimizer:
    type: Adam
    lr: 0.001
```

**代码行为**:
- 训练时：使用配置中指定的 `StockTrainer`
- 评估时：使用配置中指定的 `SyncStockEvaluator`
- 可以通过修改配置切换组件

**切换组件示例**:
```yaml
# 切换到 SimpleTrainer
main:
  runner:
    trainer: SimpleTrainer  # 只需修改这一行
```

---

## 组件创建流程对比

### SimpleRunner 流程
```
SimpleRunner.run('train')
    ↓
直接创建 SimpleTrainer(ctx, model, loss_func, optim)
    ↓
SimpleTrainer 内部创建 SimpleTracer
    ↓
开始训练
```

### GeneralRunner 流程
```
GeneralRunner.run('train')
    ↓
create_trainer(ctx)
    ↓
读取配置 main.runner.trainer = "StockTrainer"
    ↓
get_subclass_by_name(TrainerBase, "StockTrainer")
    ↓
创建 StockTrainer(ctx, model, loss_func, optim)
    ↓
StockTrainer 内部使用配置创建组件
    ↓
开始训练
```

---

## 使用建议

### 选择 SimpleRunner 当：
- ✅ 快速原型开发
- ✅ 简单固定的训练流程
- ✅ 不需要切换组件
- ✅ 代码简单易懂优先

### 选择 GeneralRunner 当：
- ✅ 生产环境
- ✅ 需要灵活切换组件
- ✅ 多实验对比（不同 Trainer/Evaluator）
- ✅ 配置驱动优先
- ✅ 需要高度可配置性

---

## 配置驱动 vs 硬编码

### SimpleRunner（硬编码）
**优点**:
- 代码简单直接
- 不需要理解配置结构
- 快速上手

**缺点**:
- 不够灵活
- 切换组件需要修改代码
- 不利于多实验对比

### GeneralRunner（配置驱动）
**优点**:
- 高度灵活
- 切换组件只需修改配置
- 易于多实验对比
- 代码复用性好

**缺点**:
- 需要理解配置结构
- 配置错误可能导致运行时错误
- 代码相对复杂

---

## 关键区别总结

### 1. 组件创建方式
- **SimpleRunner**: 配置优先，有默认值（支持从配置读取 trainer/evaluator，否则使用默认值）
- **GeneralRunner**: 完全配置驱动，通过工厂函数创建

### 2. 配置依赖
- **SimpleRunner**: 部分依赖（支持 trainer/evaluator 配置，有默认值）
- **GeneralRunner**: 完全依赖（包括组件类型）

### 3. 灵活性
- **SimpleRunner**: 中等（支持配置，有默认值）
- **GeneralRunner**: 高（完全配置驱动）

### 4. 适用场景
- **SimpleRunner**: 快速原型、简单场景、需要默认行为
- **GeneralRunner**: 生产环境、复杂场景、需要完全控制

---

## 注意事项

1. **配置格式**: `GeneralRunner` 需要配置 `main.runner.trainer/evaluator/tracer` 等
2. **组件类型**: 配置中的组件类型必须是已注册的类名（如 `StockTrainer`、`SimpleEvaluator`）
3. **SimpleRunner 配置支持**: `SimpleRunner` 现在支持从配置读取 `main.runner.trainer` 和 `main.runner.evaluator`，如果未配置则使用默认值（trainer: `SimpleTrainer`，evaluator: `StockEvaluator`）
4. **默认行为**: 
   - `SimpleRunner`: 如果配置中未指定 trainer/evaluator，使用默认值
   - `GeneralRunner`: 如果配置中未指定组件类型，会报错或使用默认值（取决于具体实现）
5. **训练时 num_days**: `StockTrainer` 会自动从 dataset 获取 `num_valid_days` 并传递给 `StockTracer.summary()`，这样可以保留 2D 数据结构，使得 `PearsonCorrelationAll` 等指标可以计算每日 IC 后平均

---

## 扩展阅读

- [Trainer 模块说明](../trainer/README.md)
- [Evaluator 模块说明](../evaluator/README.md)
- [Tracer 模块说明](../tracer/README.md)
- [Engine 工厂函数](../runner/engine.py)
