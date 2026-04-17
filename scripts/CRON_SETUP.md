# Pipeline 定时任务配置说明

在云服务器上每个 A 股交易日 8:30 自动执行 pipeline。

## 1. 准备包装脚本

已提供 `scripts/run_pipeline_daily.sh`，执行前会：
- 激活 conda 环境 `pytorch_env`
- 在项目根目录执行 pipeline
- 日志写入 `./logs/{YYYYMMDD}.log`

### 部署前修改配置

编辑 `run_pipeline_daily.sh` 顶部的配置：

```bash
# Conda 安装路径（根据实际环境修改）
CONDA_PATH="${CONDA_PATH:-$HOME/miniconda3}"   # 或 ~/anaconda3

# 若项目不在默认位置，可设置环境变量
export PROJECT_DIR=/path/to/backup_for_e2e
```

### 赋予执行权限

```bash
chmod +x scripts/run_pipeline_daily.sh
```

### 测试运行

```bash
cd /path/to/backup_for_e2e
./scripts/run_pipeline_daily.sh
```

## 2. 配置 Crontab（推荐）

每个工作日 8:30 执行（周一至周五，排除周末）：

```bash
crontab -e
```

添加：

```cron
# 每个 A 股交易日 8:30 执行 pipeline（需配置 CONDA_PATH 和 PROJECT_DIR）
30 8 * * 1-5 CONDA_PATH=/path/to/miniconda3 PROJECT_DIR=/path/to/backup_for_e2e /path/to/backup_for_e2e/scripts/run_pipeline_daily.sh >> /path/to/backup_for_e2e/logs/cron.log 2>&1
```

**说明：**
- `30 8 * * 1-5`：8:30，周一至周五
- `CONDA_PATH`：你的 conda 安装路径（如 `$HOME/miniconda3`）
- `PROJECT_DIR`：项目根目录
- 末尾的 `>> .../logs/cron.log 2>&1`：记录 cron 自身的输出（可选）

**示例（假设项目在 `/home/user/backup_for_e2e`，conda 在 `/home/user/miniconda3`）：**

```cron
30 8 * * 1-5 CONDA_PATH=/home/user/miniconda3 PROJECT_DIR=/home/user/backup_for_e2e /home/user/backup_for_e2e/scripts/run_pipeline_daily.sh >> /home/user/backup_for_e2e/logs/cron.log 2>&1
```

## 3. 云服务时区

确保服务器时区为 **中国时区**（东八区）：

```bash
# 查看当前时区
timedatectl

# 若为 UTC，可改为上海时区
sudo timedatectl set-timezone Asia/Shanghai
```

## 4. 关于 A 股节假日

Pipeline **已内置交易日判断**：在自动模式（未指定 `--end-date`）下，会通过 tushare 的 `trade_cal` 判断今日是否为 A 股交易日；若非交易日，则直接退出并输出 `今日 YYYYMMDD 非A股交易日，跳过执行`。

因此 crontab 使用 `1-5`（周一至周五）即可，节假日当天 pipeline 会自动跳过，无需额外配置。

## 5. 执行结果通知（钉钉 / 企业微信 / 个人微信）

Pipeline 执行完成后，可自动向钉钉或企业微信群发送成功/失败通知。配置写在项目根目录的 `.env` 中（与 TUSHARE_TOKEN 同文件），脚本会自动加载。

### 5.1 配置步骤

在 `.env` 中追加通知相关变量即可（参考 `.env.example`）。支持钉钉、企业微信、**个人微信（PushPlus）** 三种方式，可同时配置多个。

### 5.2 个人微信（PushPlus，推荐）

1. 打开 https://www.pushplus.plus 注册
2. 关注「PushPlus 推送加」微信公众号
3. 在个人中心复制 **token**

在 `.env` 中填入：

```
PUSHPLUS_TOKEN=你的token
```

免费、无需建群，消息直接推送到个人微信。

### 5.3 钉钉

1. 钉钉群 → **群设置 → 智能群助手 → 添加机器人 → 自定义**
2. 安全设置选择「加签」或「自定义关键词」
3. 复制 Webhook 地址，在 `.env` 中填入 `DINGTALK_WEBHOOK`、`DINGTALK_SECRET`（若加签）

### 5.4 企业微信

1. 企业微信群 → **群设置 → 群机器人 → 添加机器人**
2. 复制 Webhook 地址，在 `.env` 中填入 `WECOM_WEBHOOK`

### 5.5 Crontab 配置

`.env` 已加入 `.gitignore`，不会提交。crontab 只需配置路径相关变量，webhook 从 .env 读取：

```cron
30 8 * * 1-5 CONDA_PATH=/path/to/miniconda3 PROJECT_DIR=/path/to/backup_for_e2e /path/to/backup_for_e2e/scripts/run_pipeline_daily.sh >> /path/to/backup_for_e2e/logs/cron.log 2>&1
```

### 5.6 通知内容

- **启动**：`🚀 Pipeline 启动，执行中` + 日期时间
- **成功**：`✅ Pipeline 执行成功` + 日期时间
- **失败**：`❌ Pipeline 执行失败` + 退出码和日志路径

### 5.7 Windows 本地 Trader（run_trader.ps1）

Windows 定时任务执行 `run_trader.ps1` 时，同样支持启动前、完成后的通知。需在项目根目录配置 `.env`（与云服务器相同），填入 `DINGTALK_WEBHOOK`、`WECOM_WEBHOOK` 或 `PUSHPLUS_TOKEN`。

## 6. 其他调度方式

### 6.1 systemd timer（可选）

若更倾向用 systemd，可创建 service 和 timer：

```ini
# /etc/systemd/system/pipeline-daily.service
[Unit]
Description=Daily A-share Pipeline
After=network.target

[Service]
Type=oneshot
Environment="CONDA_PATH=/path/to/miniconda3"
Environment="PROJECT_DIR=/path/to/backup_for_e2e"
ExecStart=/path/to/backup_for_e2e/scripts/run_pipeline_daily.sh
```

```ini
# /etc/systemd/system/pipeline-daily.timer
[Unit]
Description=Run pipeline at 8:30 on weekdays

[Timer]
OnCalendar=Mon..Fri *-*-* 08:30:00
Persistent=true

[Install]
WantedBy=timers.target
```

启用：

```bash
sudo systemctl daemon-reload
sudo systemctl enable pipeline-daily.timer
sudo systemctl start pipeline-daily.timer
```
