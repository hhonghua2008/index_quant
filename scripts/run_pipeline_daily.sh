#!/bin/bash
# 每日 A 股交易日 8:30 执行的 Pipeline 包装脚本
# 用法: 由 cron 或 systemd timer 调用
# 需先配置 CONDA_PATH 和 PROJECT_DIR（见下方）
# 可选: 配置 DINGTALK_WEBHOOK 或 WECOM_WEBHOOK 以在完成后发送通知

set -e

# ============ 配置区域（部署时请修改） ============
# Conda 安装路径（根据实际环境修改，常见: ~/miniconda3 或 ~/anaconda3）
CONDA_PATH="${CONDA_PATH:-$HOME/miniconda3}"
# 项目根目录（脚本所在目录的上级）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
CONDA_ENV="${CONDA_ENV:-pytorch_env}"

# 当前日期 (YYYYMMDD)，用于日志文件名
CURRENT_DATE=$(date +%Y%m%d)
LOG_DIR="$PROJECT_DIR/logs"
LOG_FILE="$LOG_DIR/${CURRENT_DATE}.log"

# 加载 .env 配置（含 TUSHARE_TOKEN、通知 webhook 等）
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
fi

# ============ 执行 ============
mkdir -p "$LOG_DIR"

# 发送启动通知（若已配置）
if [ -n "$DINGTALK_WEBHOOK" ] || [ -n "$WECOM_WEBHOOK" ] || [ -n "$PUSHPLUS_TOKEN" ]; then
    cd "$PROJECT_DIR"
    python scripts/notify.py start "Pipeline 启动，执行中"
fi

_run_pipeline() {
    if [ -f "$CONDA_PATH/etc/profile.d/conda.sh" ]; then
        source "$CONDA_PATH/etc/profile.d/conda.sh"
        conda activate "$CONDA_ENV"
        cd "$PROJECT_DIR"
        python pipeline/pipeline.py \
            --config resource/huatai/yamls/pipeline_linux.yaml \
            --log "$LOG_FILE"
    else
        if [ ! -x "$CONDA_PATH/bin/conda" ]; then
            echo "错误: 未找到 conda，请设置正确的 CONDA_PATH（当前: $CONDA_PATH）" >&2
            return 1
        fi
        export PATH="$CONDA_PATH/bin:$PATH"
        cd "$PROJECT_DIR"
        conda run -n "$CONDA_ENV" python pipeline/pipeline.py \
            --config resource/huatai/yamls/pipeline_linux.yaml \
            --log "$LOG_FILE"
    fi
}

_run_pipeline
EXIT_CODE=$?

# 发送通知（若已配置 DINGTALK_WEBHOOK、WECOM_WEBHOOK 或 PUSHPLUS_TOKEN）
if [ -n "$DINGTALK_WEBHOOK" ] || [ -n "$WECOM_WEBHOOK" ] || [ -n "$PUSHPLUS_TOKEN" ]; then
    cd "$PROJECT_DIR"
    if [ $EXIT_CODE -eq 0 ]; then
        python scripts/notify.py success "Pipeline 执行完成"
    else
        python scripts/notify.py failure "退出码: $EXIT_CODE，详见日志 $LOG_FILE"
    fi
fi

exit $EXIT_CODE
