# 每日数据流程自动化脚本

## 功能说明

`daily_pipeline.py` 是一个自动化脚本，用于依次执行以下5个数据处理流程：

1. **USIM数据下载和转换** - 下载原始数据并转换为USIM格式
2. **RAMA特征提取 (daily_m)** - 提取市场特征数据
3. **RAMA标签提取 (daily_label)** - 提取标签数据
4. **ATOM模型预测** - 使用模型进行预测
5. **预测转持仓** - 将预测结果转换为持仓文件

## 特性

- **自动日期计算**: `end_date` 默认为当天日期，`start_date` 自动设置为 `end_date` 前一年
- **按日期组织文件**: 所有输出文件（除 `raw_data`）按日期保存在不同目录下
- **自动路径适配**: 后续流程自动读取上一个流程的输出文件
- **完整日志记录**: 每个步骤的日志保存在对应日期的日志目录下

## 使用方法

### 配置文件方式（推荐）

脚本支持通过 YAML 配置文件进行配置，默认配置文件位于 `yamls/script/daily_pipeline.yaml`。

### 配置文件说明

配置文件支持以下配置项：

```yaml
# ==================== 日期配置 ====================
end_date: null      # 结束日期（YYYYMMDD格式），null表示使用当天
start_date: null    # 开始日期（YYYYMMDD格式），null表示自动计算
backdays: 365       # USIM流程需要的历史数据天数

# ==================== 目录配置 ====================
base_dir: ./run_dir/offline/      # 所有数据的根目录（所有流程文件会自动保存在 base_dir/YYYYMMDD/ 目录下）

# ==================== 模型配置 ====================
atom_model_path: output/checkpoint/daily_m.best.pth.tar  # ATOM预测模型路径

# ==================== 流程配置文件模板 ====================
# 各个流程的原始配置文件模板路径（相对路径相对于项目根目录，或使用绝对路径）
config_templates:
  usim: yamls/usim/usim.yaml
  rama_daily_m: yamls/rama/dump_daily_m.yaml
  rama_daily_label: yamls/rama/dump_label.yaml
  atom_predict: yamls/atom/daily_m.yaml
  pred_to_hold: yamls/script/pred_to_hold_topn.yaml

# ==================== 执行控制 ====================
steps: []  # 要执行的步骤列表，空列表表示执行所有步骤
           # 可选值: usim, rama_daily_m, rama_daily_label, atom_predict, pred_to_hold
```

### 日期计算规则

- **end_date**: 
  - 如果为 `null`，则使用当天日期
  - 如果指定日期（如 `20250128`），则使用指定日期
  
- **start_date**: 
  - **如果为 `null`（未指定）**：
    - **USIM流程**: `start_date = end_date - backdays`（默认365天前）
    - **其他流程**: `start_date = end_date`（只处理当天的数据）
  - **如果指定了 `start_date`**：
    - **USIM流程**: `start_date = start_date - backdays`（从指定日期往前推backdays天）
    - **其他流程**: `start_date = start_date`（使用指定的开始日期）

- **backdays**: 
  - USIM流程需要的历史数据天数
  - 默认值为 365 天
  - **示例1**：如果 `end_date=20250128`, `start_date=null`, `backdays=365`：
    - USIM: `start_date = 20250128 - 365 = 20240128`
    - 其他流程: `start_date = 20250128`
  - **示例2**：如果 `end_date=20250128`, `start_date=20250101`, `backdays=365`：
    - USIM: `start_date = 20250101 - 365 = 20240101`
    - 其他流程: `start_date = 20250101`

### 路径说明

- **base_dir**: 
  - 所有数据的根目录
  - 所有流程的输出会保存在 `base_dir/YYYYMMDD/流程名/` 目录下
  - 配置文件会自动保存在 `base_dir/YYYYMMDD/yamls/` 目录下
  - 日志文件会自动保存在 `base_dir/YYYYMMDD/logs/` 目录下
  - 支持相对路径（相对于项目根目录）或绝对路径
  - 例如：`./run_dir/offline/` 或 `/data/run_dir/offline/`
  
- **atom_model_path**: 
  - 支持相对路径（相对于项目根目录）或绝对路径
  - 例如：`output/checkpoint/daily_m.best.pth.tar` 或 `/models/daily_m.best.pth.tar`
  
- **config_templates**: 
  - 各个流程的原始配置文件模板路径
  - 支持相对路径（相对于项目根目录）或绝对路径
  - 这些模板文件会被读取并修改后保存到 `config_base_dir/YYYYMMDD/` 目录下
  - 如果未指定，则使用默认路径

### 基本用法

```bash
# 使用默认配置文件
python script/daily_pipeline.py

# 指定配置文件
python script/daily_pipeline.py --config yamls/script/daily_pipeline.yaml

# 命令行参数覆盖配置文件
python script/daily_pipeline.py --end-date 20250128 --base-dir /path/to/output
```

### 命令行参数

- `--config`: 配置文件路径，默认为 `yamls/script/daily_pipeline.yaml`
- `--end-date`: 结束日期（YYYYMMDD格式），覆盖配置文件中的设置
- `--start-date`: 开始日期（YYYYMMDD格式），覆盖配置文件中的设置
- `--backdays`: USIM流程需要的历史数据天数，覆盖配置文件中的设置
- `--base-dir`: 基础输出目录，覆盖配置文件中的设置
- `--atom-model-path`: ATOM预测时使用的模型路径，覆盖配置文件中的设置
- `--steps`: 要执行的步骤列表，覆盖配置文件中的设置。可选值：
  - `usim`: USIM数据下载和转换
  - `rama_daily_m`: RAMA特征提取
  - `rama_daily_label`: RAMA标签提取
  - `atom_predict`: ATOM模型预测
  - `pred_to_hold`: 预测转持仓
- `--no-resume`: 禁用断点续传，强制重新执行所有步骤
- `--log`: 日志文件路径（可选，默认使用日期目录下的日志文件）


### 示例

```bash
# 使用配置文件执行完整流程
python script/daily_pipeline.py

# 使用配置文件，但覆盖结束日期
python script/daily_pipeline.py --end-date 20250128

# 只执行前3个步骤
python script/daily_pipeline.py --steps usim rama_daily_m rama_daily_label

# 从特征提取开始执行（跳过数据下载）
python script/daily_pipeline.py --steps rama_daily_m rama_daily_label atom_predict pred_to_hold

# 指定自定义配置文件和模型路径
python script/daily_pipeline.py --config custom_config.yaml --atom-model-path output/checkpoint/custom_model.pth.tar

# 启用断点续传（默认，如果之前执行失败会自动继续）
python script/daily_pipeline.py

# 禁用断点续传，强制重新执行所有步骤
python script/daily_pipeline.py --no-resume

# 如果某个步骤失败，修复后重新运行会自动从中断处继续
python script/daily_pipeline.py --end-date 20250128
```

## 目录结构

脚本会自动创建以下目录结构（所有流程按日期组织：`base_dir/YYYYMMDD/流程名`）：

```
run_dir/offline/                 # base_dir（可在配置文件中指定）
├── raw_data/                    # 原始数据（不按日期分目录）
├── usim/
│   └── YYYYMMDD/                # USIM输出（按日期）
├── features/
│   ├── daily_m/
│   │   └── YYYYMMDD/            # 特征数据（按日期）
│   └── daily_label/
│       └── YYYYMMDD/            # 标签数据（按日期）
├── rama/
│   └── YYYYMMDD/                # RAMA数据库（按日期）
├── sig2hold/
│   └── YYYYMMDD/                # 持仓文件（按日期）
└── yamls/                       # 配置文件目录（自动创建在 base_dir 下）
    └── YYYYMMDD/                # 按日期命名的配置文件目录
        ├── usim.yaml            # 修改后的USIM配置文件
        ├── dump_daily_m.yaml    # 修改后的RAMA特征配置文件
        ├── dump_label.yaml      # 修改后的RAMA标签配置文件
        ├── atom_daily_m.yaml    # 修改后的ATOM预测配置文件
        ├── pred_to_hold_topn.yaml  # 修改后的预测转持仓配置文件
        └── progress.json        # 执行进度文件（断点续传使用）

yamls/                           # 项目根目录下的模板配置文件
├── script/
│   └── daily_pipeline.yaml      # 主配置文件（命令行指定）
├── usim/
│   └── usim.yaml                # USIM模板（在 config_templates 中指定）
├── rama/
│   ├── dump_daily_m.yaml        # RAMA特征模板（在 config_templates 中指定）
│   └── dump_label.yaml          # RAMA标签模板（在 config_templates 中指定）
├── atom/
│   └── daily_m.yaml             # ATOM模板（在 config_templates 中指定）
└── script/
    └── pred_to_hold_topn.yaml   # 预测转持仓模板（在 config_templates 中指定）
```

## 输出文件

执行完成后，主要输出文件位于（所有文件都在 `base_dir/YYYYMMDD/` 目录下）：

- **持仓文件**: `run_dir/offline/YYYYMMDD/sig2hold/hold_top.csv`
- **预测文件**: `run_dir/offline/YYYYMMDD/predictions/pred_daily_m/daily_m.csv`
- **特征文件**: `run_dir/offline/YYYYMMDD/features/daily_m/features.npy`
- **标签文件**: `run_dir/offline/YYYYMMDD/features/daily_label/label.npy`
- **配置文件**: `run_dir/offline/YYYYMMDD/yamls/` 目录下的所有配置文件（用于查看和调试）
- **日志文件**: `run_dir/offline/YYYYMMDD/logs/` 目录下的所有日志文件

## 自动适配功能

脚本会自动适配以下配置：

1. **日期范围**: 根据配置文件和命令行参数自动计算 `start_date` 和 `end_date`
2. **文件路径**: 所有流程的输出路径自动适配到 `base_dir/YYYYMMDD/流程名/` 目录下
3. **数据shape**: **ATOM预测配置中的shape会自动从上游流程产出的数据文件中读取并更新**
   - 自动读取 `features.npy` 和 `label.npy` 的实际shape
   - 更新atom配置文件中的 `data.predict.subdataset_list` 下的shape字段
   - 确保shape与实际数据匹配，避免shape不匹配的错误

## 定时执行

可以使用 `cron` 或 `systemd timer` 设置每日自动执行：

### Cron 示例

```bash
# 编辑 crontab
crontab -e

# 添加以下行（每天凌晨2点执行）
0 2 * * * cd /path/to/project && /usr/bin/python script/daily_pipeline.py >> logs/cron.log 2>&1
```

### Systemd Timer 示例

创建 `/etc/systemd/system/daily-pipeline.service`:

```ini
[Unit]
Description=Daily Data Pipeline
After=network.target

[Service]
Type=oneshot
User=your_user
WorkingDirectory=/path/to/project
ExecStart=/usr/bin/python script/daily_pipeline.py
```

创建 `/etc/systemd/system/daily-pipeline.timer`:

```ini
[Unit]
Description=Run Daily Pipeline Daily
Requires=daily-pipeline.service

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
```

启用定时器：

```bash
sudo systemctl enable daily-pipeline.timer
sudo systemctl start daily-pipeline.timer
```

## 注意事项

1. **原始数据目录**: `raw_data` 目录不按日期分目录，所有日期的原始数据都保存在 `base_dir/raw_data/` 目录下
2. **目录结构**: 所有流程的输出按日期组织在 `base_dir/YYYYMMDD/流程名/` 目录下，例如：
   - `base_dir/YYYYMMDD/usim/` - USIM输出
   - `base_dir/YYYYMMDD/features/daily_m/` - 特征数据
   - `base_dir/YYYYMMDD/rama/` - RAMA数据库
   - `base_dir/YYYYMMDD/predictions/` - 预测结果
   - `base_dir/YYYYMMDD/sig2hold/` - 持仓文件
3. **配置文件**: 脚本会创建临时配置文件（保存在 `base_dir/YYYYMMDD/yamls/` 目录下）
4. **日志文件**: 所有日志文件保存在 `base_dir/YYYYMMDD/logs/` 目录下
5. **RAMA配置**: rama 配置文件中的 `sql.options.database` 不会被自动替换，保持模板中的原始值
6. **错误处理**: 如果某个步骤失败，脚本会记录错误并停止执行，进度会自动保存
7. **路径要求**: 确保所有必要的目录都有写入权限

## 断点续传功能

脚本支持断点续传功能，可以从中断的地方继续执行：

### 工作原理

1. **进度记录**: 每个步骤执行完成后，会在 `base_dir/YYYYMMDD/yamls/progress.json` 中记录进度
2. **配置验证**: 通过配置哈希值验证配置是否相同，如果配置改变则重新开始
3. **文件检查**: 跳过已完成的步骤前会检查输出文件是否存在
4. **自动恢复**: 下次执行相同配置时，会自动跳过已完成的步骤

### 使用方式

```bash
# 默认启用断点续传
python script/daily_pipeline.py

# 禁用断点续传，强制重新执行所有步骤
python script/daily_pipeline.py --no-resume

# 如果某个步骤失败，修复后重新运行会自动从中断处继续
python script/daily_pipeline.py
```

### 进度文件格式

进度文件保存在 `base_dir/YYYYMMDD/yamls/progress.json`，格式如下：

```json
{
  "completed_steps": ["usim", "rama_daily_m"],
  "config_hash": "abc123def456...",
  "last_update": "2026-01-28T15:40:05"
}
```

- `completed_steps`: 已完成的步骤列表
- `config_hash`: 配置的哈希值（用于验证配置是否相同）
- `last_update`: 最后更新时间（ISO格式）

### 步骤完成检查

每个步骤的完成状态通过检查输出文件来判断（所有路径都在 `base_dir/YYYYMMDD/` 下）：
- **usim**: 检查 `YYYYMMDD/usim/BaseData/close.npy` 是否存在
- **rama_daily_m**: 检查 `YYYYMMDD/features/daily_m/features.npy` 是否存在
- **rama_daily_label**: 检查 `YYYYMMDD/features/daily_label/label.npy` 是否存在
- **atom_predict**: 检查 `YYYYMMDD/predictions/**/*.csv` 是否存在
- **pred_to_hold**: 检查 `YYYYMMDD/sig2hold/hold_top.csv` 是否存在

### 注意事项

- **配置验证**: 如果配置改变（日期、路径等），会自动重新开始执行
- **文件验证**: 如果步骤标记为已完成但输出文件不存在，会重新执行该步骤
- **自动清理**: 所有步骤完成后，进度文件会自动删除
- **中断恢复**: 如果流程执行失败，进度会自动保存，下次执行相同配置时会从中断处继续

## 故障排查

如果遇到问题，请检查：

1. **日志文件**: 查看 `base_dir/YYYYMMDD/logs/` 目录下的日志文件
2. **配置文件**: 检查 `base_dir/YYYYMMDD/yamls/` 目录下的配置文件是否正确
3. **进度文件**: 检查 `base_dir/YYYYMMDD/yamls/progress.json` 了解执行进度
4. **文件权限**: 确保有足够的权限创建目录和文件
5. **依赖检查**: 确保所有必要的Python包都已安装（包括 `numpy`）
6. **命令格式**: 确保 `main_atom.py` 使用正确的子命令格式（`predict` 必须在 `-c` 之前）
7. **RAMA配置**: 注意 rama 配置文件中的 `sql.options.database` 不会被自动替换，保持模板中的原始值
8. **Shape不匹配**: 如果遇到shape不匹配的错误，检查：
   - 上游流程（rama_daily_m, rama_daily_label）是否成功执行
   - 数据文件（`features.npy`, `label.npy`）是否存在
   - 脚本会自动读取并更新shape，如果仍有问题，检查日志中的shape信息

## 相关文件

- **主配置文件**: `yamls/script/daily_pipeline.yaml` - 每日流程的主配置文件（通过 `--config` 命令行参数指定）
- **配置示例**: `script/example_daily_pipeline_config.yaml` - 配置文件示例和说明
- **原始配置文件模板**: 在 `daily_pipeline.yaml` 的 `config_templates` 中指定，默认位于 `yamls/` 目录下的各个模块配置文件
- **修改后的配置文件**: 执行时会根据日期自动修改原始配置文件模板，并保存到 `base_dir/YYYYMMDD/yamls/` 目录下：
  - `run_dir/offline/YYYYMMDD/yamls/usim.yaml` - USIM配置文件
  - `run_dir/offline/YYYYMMDD/yamls/dump_daily_m.yaml` - RAMA特征配置文件（注意：不会替换 `sql.options.database`）
  - `run_dir/offline/YYYYMMDD/yamls/dump_label.yaml` - RAMA标签配置文件
  - `run_dir/offline/YYYYMMDD/yamls/atom_daily_m.yaml` - ATOM预测配置文件
  - `run_dir/offline/YYYYMMDD/yamls/pred_to_hold_topn.yaml` - 预测转持仓配置文件
  - `run_dir/offline/YYYYMMDD/yamls/progress.json` - 执行进度文件（断点续传使用）

这些配置文件会根据主配置文件（`daily_pipeline.yaml`）中的设置自动更新日期、路径等信息，方便后续查看和调试。

**注意**: 
- 主配置文件路径通过命令行 `--config` 参数指定
- 其他流程的模板配置文件路径在主配置文件的 `config_templates` 中指定
- 修改后的配置文件自动保存在 `base_dir/YYYYMMDD/yamls/` 目录下（与数据目录在同一日期目录下）
- **RAMA配置**: rama 配置文件中的 `sql.options.database` 不会被自动替换，保持模板中的原始值

## 配置优先级

配置的优先级顺序（从高到低）：

1. **命令行参数** - 最高优先级
2. **配置文件** - 中等优先级
3. **默认值** - 最低优先级

例如：
- 如果配置文件中 `end_date: 20250128`，但命令行指定 `--end-date 20250130`，则使用 `20250130`
- 如果配置文件中 `base_dir: ./run_dir/offline/`，但命令行指定 `--base-dir /custom/path`，则使用 `/custom/path`
