# 快速开始指南

## 服务器部署快速步骤

### 步骤 1: 检查并初始化 Conda

```bash
# 方法一：使用辅助脚本（推荐）
source setup_conda.sh

# 方法二：手动初始化（如果知道 conda 路径）
source ~/miniconda3/etc/profile.d/conda.sh
# 或
source ~/anaconda3/etc/profile.d/conda.sh
```

### 步骤 2: 运行部署脚本

```bash
# 重要：使用 bash，不要使用 sh！
bash deploy.sh
```

### 步骤 3: 验证部署

```bash
# 激活环境
conda activate pytorch_env

# 验证安装
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import pandas; print('Pandas:', pandas.__version__)"
```

## 常见错误快速解决

### 错误 1: "Bad substitution"

**原因**: 使用了 `sh` 而不是 `bash`

**解决**:
```bash
bash deploy.sh  # 正确
# 不要使用: sh deploy.sh
```

### 错误 2: "conda 命令未找到"

**解决**:
```bash
# 先初始化 conda
source setup_conda.sh

# 然后运行部署
bash deploy.sh
```

### 错误 3: Conda 未安装

**解决**: 安装 Miniconda
```bash
# 下载
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# 安装
bash Miniconda3-latest-Linux-x86_64.sh

# 初始化
source ~/.bashrc

# 运行部署
bash deploy.sh
```

## 一键命令（如果 conda 已安装并初始化）

```bash
bash deploy.sh
```

## 完整流程示例

```bash
# 1. 进入项目目录
cd ~/workshop/end2end

# 2. 初始化 conda（如果需要）
source setup_conda.sh

# 3. 运行部署
bash deploy.sh

# 4. 等待部署完成（可能需要 10-30 分钟）

# 5. 激活环境并测试
conda activate pytorch_env
python -c "import torch; print('部署成功！')"
```

## 需要帮助？

查看详细文档: `DEPLOYMENT.md`
