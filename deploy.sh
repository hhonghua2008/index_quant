#!/bin/bash
# -*- coding:utf-8 -*-
# Linux 一键部署脚本 - 部署项目到 Linux 服务器
# 使用方法: bash deploy.sh [环境名称，默认: pytorch_env]
# 注意: 请使用 bash 运行，不要使用 sh
# Windows 用户请使用: powershell -ExecutionPolicy Bypass -File deploy.ps1

set -e  # 遇到错误立即退出

# 检查是否使用 bash 运行
if [ -z "$BASH_VERSION" ]; then
    echo "错误: 请使用 bash 运行此脚本"
    echo "使用方法: bash deploy.sh"
    echo "不要使用: sh deploy.sh"
    exit 1
fi

# 设置默认环境名
if [ -z "$1" ]; then
    ENV_NAME="pytorch_env"
else
    ENV_NAME="$1"
fi

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

echo "=========================================="
echo "开始部署项目到服务器"
echo "项目目录: $PROJECT_DIR"
echo "环境名称: $ENV_NAME"
echo "=========================================="

# 查找 conda 命令
CONDA_CMD=""
if command -v conda &> /dev/null; then
    CONDA_CMD="conda"
elif [ -f "$HOME/anaconda3/bin/conda" ]; then
    CONDA_CMD="$HOME/anaconda3/bin/conda"
elif [ -f "$HOME/miniconda3/bin/conda" ]; then
    CONDA_CMD="$HOME/miniconda3/bin/conda"
elif [ -f "/opt/anaconda3/bin/conda" ]; then
    CONDA_CMD="/opt/anaconda3/bin/conda"
elif [ -f "/opt/miniconda3/bin/conda" ]; then
    CONDA_CMD="/opt/miniconda3/bin/conda"
elif [ -f "/usr/local/anaconda3/bin/conda" ]; then
    CONDA_CMD="/usr/local/anaconda3/bin/conda"
elif [ -f "/usr/local/miniconda3/bin/conda" ]; then
    CONDA_CMD="/usr/local/miniconda3/bin/conda"
fi

# 如果找到 conda，初始化它
if [ -n "$CONDA_CMD" ]; then
    echo "找到 conda: $CONDA_CMD"
    # 获取 conda 的安装目录
    CONDA_BASE="$($CONDA_CMD info --base 2>/dev/null || echo "")"
    if [ -n "$CONDA_BASE" ]; then
        echo "Conda 基础目录: $CONDA_BASE"
        # 初始化 conda
        if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
            echo "初始化 conda..."
            source "$CONDA_BASE/etc/profile.d/conda.sh"
        elif [ -f "$CONDA_BASE/bin/activate" ]; then
            # 备用方法：直接添加到 PATH
            export PATH="$CONDA_BASE/bin:$PATH"
        fi
    else
        # 如果无法获取 base，尝试直接添加到 PATH
        CONDA_DIR="$(dirname "$CONDA_CMD")"
        export PATH="$CONDA_DIR:$PATH"
    fi
    # 重新检查 conda 是否可用
    if ! command -v conda &> /dev/null; then
        CONDA_CMD=""
    fi
fi

# 如果仍然找不到 conda
if [ -z "$CONDA_CMD" ] || ! command -v conda &> /dev/null; then
    echo "错误: 未找到 conda 命令"
    echo ""
    echo "请尝试以下方法之一:"
    echo "1. 安装 Miniconda:"
    echo "   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "   bash Miniconda3-latest-Linux-x86_64.sh"
    echo "   source ~/.bashrc"
    echo ""
    echo "2. 如果已安装 conda，请确保已初始化:"
    echo "   source ~/miniconda3/etc/profile.d/conda.sh"
    echo "   或"
    echo "   source ~/anaconda3/etc/profile.d/conda.sh"
    echo ""
    echo "3. 手动指定 conda 路径:"
    echo "   export PATH=\$HOME/miniconda3/bin:\$PATH"
    echo "   bash deploy.sh"
    exit 1
fi

# 确保 conda 可用
CONDA_CMD="conda"

# 检查环境是否存在
if $CONDA_CMD env list | grep -q "^${ENV_NAME}[[:space:]]"; then
    echo "环境 ${ENV_NAME} 已存在，是否重新创建？(y/N)"
    read -r response
    if echo "$response" | grep -qi "^y"; then
        echo "删除现有环境..."
        $CONDA_CMD env remove -n "$ENV_NAME" -y
        CREATE_ENV=true
    else
        echo "使用现有环境 ${ENV_NAME}"
        CREATE_ENV=false
    fi
else
    CREATE_ENV=true
fi

# 创建或更新环境
if [ "$CREATE_ENV" = true ]; then
    echo "=========================================="
    echo "创建 conda 环境: ${ENV_NAME}"
    echo "=========================================="
    
    if [ -f "$PROJECT_DIR/environment.yml" ]; then
        echo "使用 environment.yml 创建环境..."
        $CONDA_CMD env create -n "$ENV_NAME" -f "$PROJECT_DIR/environment.yml"
    else
        echo "警告: 未找到 environment.yml，使用 requirements.txt 创建基础环境..."
        $CONDA_CMD create -n "$ENV_NAME" python=3.9 -y
        source "$($CONDA_CMD info --base)/etc/profile.d/conda.sh"
        conda activate "$ENV_NAME"
        if [ -f "$PROJECT_DIR/requirements.txt" ]; then
            pip install -r "$PROJECT_DIR/requirements.txt"
        fi
        conda deactivate
    fi
else
    echo "=========================================="
    echo "更新 conda 环境: ${ENV_NAME}"
    echo "=========================================="
    if [ -f "$PROJECT_DIR/environment.yml" ]; then
        $CONDA_CMD env update -n "$ENV_NAME" -f "$PROJECT_DIR/environment.yml" --prune
    fi
fi

# 激活环境并安装额外依赖
echo "=========================================="
echo "激活环境并安装依赖"
echo "=========================================="
# 确保 conda 已初始化
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    CONDA_BASE="$($CONDA_CMD info --base 2>/dev/null)"
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    fi
fi
conda activate "$ENV_NAME"

# 安装 requirements.txt 中的包（如果存在）
if [ -f "$PROJECT_DIR/requirements.txt" ]; then
    echo "安装 requirements.txt 中的依赖..."
    pip install -r "$PROJECT_DIR/requirements.txt" --upgrade
fi

# 验证关键包是否安装成功
echo "=========================================="
echo "验证关键依赖安装"
echo "=========================================="
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')" || echo "警告: PyTorch 未正确安装"
python -c "import numpy; print(f'NumPy版本: {numpy.__version__}')" || echo "警告: NumPy 未正确安装"
python -c "import pandas; print(f'Pandas版本: {pandas.__version__}')" || echo "警告: Pandas 未正确安装"
python -c "import yaml; print('PyYAML已安装')" || echo "警告: PyYAML 未正确安装"

# 创建必要的目录
echo "=========================================="
echo "创建必要的目录"
echo "=========================================="
mkdir -p "$PROJECT_DIR/logs"
mkdir -p "$PROJECT_DIR/output"
mkdir -p "$PROJECT_DIR/output/predictions"
mkdir -p "$PROJECT_DIR/checkpoints"

# 设置权限（如果需要）
if [ -w "$PROJECT_DIR/logs" ]; then
    chmod 755 "$PROJECT_DIR/logs"
fi

echo "=========================================="
echo "部署完成！"
echo "=========================================="
echo ""
echo "使用方法:"
echo "1. 激活环境: conda activate ${ENV_NAME}"
echo "2. 运行项目:"
echo "   - usim: python usim/usim.py -c yamls/usim/usim.yaml --log ./logs/usim.log"
echo "   - rama: python main_rama.py sample.yaml --log-level DEBUG"
echo "   - atom: python main_atom.py train -c yamls/atom/h_test.yaml --runner Simple"
echo ""
echo "环境信息:"
$CONDA_CMD info --envs | grep "$ENV_NAME" || echo "环境 ${ENV_NAME} 已创建"
echo ""
echo "提示: 如果遇到权限问题，请检查目录权限"
echo "=========================================="
