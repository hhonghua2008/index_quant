#!/bin/bash
# 每日数据流程执行脚本
# 这是一个简单的包装脚本，用于执行 daily_pipeline.py

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# 切换到项目根目录
cd "$PROJECT_ROOT"

# 执行 Python 脚本，传递所有参数
python script/daily_pipeline.py "$@"
