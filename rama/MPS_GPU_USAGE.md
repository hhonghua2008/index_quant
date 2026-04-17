# MacBook M2 GPU (MPS) 使用说明

## 概述

rama 目录下的代码现在支持使用 MacBook M2 的 GPU（通过 Metal Performance Shaders，MPS）进行特征挖掘计算。

## 配置方式

### 方式 1: 自动检测（推荐）

在配置文件中不指定 `device` 字段，或设置为 `'auto'`：

```yaml
device: auto  # 或者直接不写 device 字段
```

系统会自动检测并使用：
1. MPS（如果可用，MacBook M2/M1）
2. CUDA（如果可用）
3. CPU（默认）

### 方式 2: 显式指定 MPS

在配置文件中显式指定使用 MPS：

```yaml
device: mps
```

### 方式 3: 其他设备

```yaml
device: cpu   # 使用 CPU
device: cuda  # 使用 CUDA GPU（如果可用）
```

## 配置示例

### DumpRunner 配置示例

```yaml
data:
  utype: DailyUniv
  upath: /path/to/data
  start_date: 20150801
  end_date: 20171231
  backdays: 121
  valid: ALLEF
  base_data:
    open_ret_2d: return/open_ret_2d.npy
  device: auto  # 自动检测并使用 MPS

device: auto  # Runner 的设备配置

features:
  daily_H: open_ret_2d / daily_close_vol

expressions:
- daily_H

path: ./output.npy
```

### BasicRunner/BeamsearchRunner 配置示例

```yaml
data:
  utype: DailyUniv
  upath: /path/to/data
  start_date: 20150801
  end_date: 20171231
  device: mps  # 显式指定使用 MPS

device: mps  # Runner 的设备配置

features:
  daily_H: open_ret_2d / daily_close_vol

target: open_ret_2d
```

## 注意事项

1. **PyTorch 版本要求**: 需要 PyTorch 1.12+ 版本，且支持 MPS 后端
2. **macOS 要求**: 需要在 macOS 12.3+ 上运行，且使用 Apple Silicon（M1/M2/M3 等）
3. **MPS 限制**: 某些操作可能不支持 MPS，系统会自动回退到 CPU
4. **性能**: MPS 在某些操作上可能不如 CUDA 快，但对于 MacBook 用户来说是一个很好的选择

## 如何查看是否在使用 Mac GPU

### 方法 1: 运行检查脚本（推荐）

运行设备检查脚本：

```bash
python rama/check_device.py
```

这会显示：
- PyTorch 版本
- MPS (Mac GPU) 是否可用
- CUDA 是否可用
- 自动检测会选择的设备
- 各设备上创建张量的测试结果

### 方法 2: 查看运行日志

当运行 rama 代码时，会自动输出设备信息：

```
[Device] Requested: auto
[Device] Selected: mps
[Device] MPS available: True
[Device] CUDA available: False
[Device] ✓ Using Mac GPU (MPS) for computation

[Target] Device: mps:0 ✓ (Mac GPU)
```

如果看到 `✓ Using Mac GPU (MPS) for computation` 和 `Device: mps:0`，说明正在使用 Mac GPU。

### 方法 3: 在代码中检查

在 Python 中运行以下代码验证：

```python
import torch
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")

# 检查张量设备
from rama.utils.common import get_device, check_tensor_device
device = get_device('auto')
print(f"Selected device: {device}")

# 创建测试张量并检查设备
test_tensor = torch.zeros(10, device=device)
check_tensor_device(test_tensor, "Test")
```

### 方法 4: 使用系统监控工具

在 macOS 上，可以使用 Activity Monitor（活动监视器）查看 GPU 使用情况：

1. 打开 "活动监视器" (Activity Monitor)
2. 点击 "窗口" -> "GPU 历史记录" (Window -> GPU History)
3. **重要**: 在 Activity Monitor 中搜索 "python" 或 "Python" 进程（不是 "rama"）
4. 运行 rama 代码时，观察 GPU 使用率是否上升

**注意**: 
- rama 是通过 Python 运行的，所以进程名是 "python" 或 "Python"
- 如果运行了 `python rama/test_gpu_usage.py` 能看到 GPU 使用，说明 GPU 工作正常
- rama 代码运行时，GPU 使用率可能较低（取决于计算量）

或者使用命令行工具：

```bash
# 实时监控 GPU 使用情况
sudo powermetrics --samplers gpu_power -i 1000
```

### 方法 5: 在代码中添加检查点

在运行特征挖掘时，可以添加检查点查看张量设备：

```python
from rama.utils.common import check_tensor_device
import torch

# 检查目标张量
check_tensor_device(target_tensor, "Target")

# 检查输入张量
for name, tensor in input_dict.items():
    check_tensor_device(tensor, f"Input: {name}")
```

## 代码修改说明

主要修改了以下文件：

1. `rama/utils/common.py`: 添加了 `get_device()` 函数，用于自动检测和设置设备
2. `rama/runners/basic.py`: BasicRunner.Config 自动检测设备
3. `rama/runners/dump.py`: DumpRunner.Config 自动检测设备
4. `rama/dataloaders/pearson_data.py`: PearsonData.Config 自动检测设备
5. `rama/dataloaders/magic_data.py`: MagicData.Config 自动检测设备

所有修改都向后兼容，如果不指定设备或指定 'cpu'/'cuda'，行为与之前一致。
