#!/bin/bash
# 辅助脚本：帮助找到并初始化 conda
# 使用方法: source setup_conda.sh

echo "正在查找 conda..."

# 尝试多个常见位置
CONDA_PATHS=(
    "$HOME/anaconda3"
    "$HOME/miniconda3"
    "/opt/anaconda3"
    "/opt/miniconda3"
    "/usr/local/anaconda3"
    "/usr/local/miniconda3"
    "$HOME/.anaconda3"
    "$HOME/.miniconda3"
)

CONDA_FOUND=""

for path in "${CONDA_PATHS[@]}"; do
    if [ -f "$path/etc/profile.d/conda.sh" ]; then
        CONDA_FOUND="$path"
        echo "找到 conda: $path"
        source "$path/etc/profile.d/conda.sh"
        break
    elif [ -f "$path/bin/conda" ]; then
        CONDA_FOUND="$path"
        echo "找到 conda: $path"
        export PATH="$path/bin:$PATH"
        break
    fi
done

if [ -z "$CONDA_FOUND" ]; then
    echo "未找到 conda，请检查以下位置或安装 conda:"
    echo ""
    echo "安装 Miniconda:"
    echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "  bash Miniconda3-latest-Linux-x86_64.sh"
    echo "  source ~/.bashrc"
    echo ""
    echo "或者如果 conda 已安装但不在标准位置，请手动设置:"
    echo "  export PATH=/path/to/conda/bin:\$PATH"
    return 1
else
    echo "Conda 已初始化！"
    echo "运行 'conda --version' 验证"
    echo ""
    echo "现在可以运行部署脚本:"
    echo "  bash deploy.sh"
fi
