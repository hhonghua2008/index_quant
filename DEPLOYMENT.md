# 项目部署指南

本项目依赖 `pytorch_env` conda 环境。本文档说明如何将项目部署到服务器上。

## 环境依赖

项目需要以下主要依赖：
- Python 3.9
- PyTorch 2.4.1
- NumPy, Pandas, SciPy
- 其他科学计算和机器学习库

完整的依赖列表请查看：
- `environment.yml` - Conda 环境配置（推荐）
- `requirements.txt` - Pip 依赖列表

## 一键部署（推荐）

### 方法一：使用 deploy.sh 脚本（推荐）

**重要**: 请使用 `bash` 运行脚本，不要使用 `sh`！

```bash
# 如果 conda 未初始化，先运行：
source setup_conda.sh

# 使用默认环境名 pytorch_env
bash deploy.sh

# 或指定自定义环境名
bash deploy.sh my_env_name
```

**如果遇到 "conda 命令未找到" 错误**:

1. **方法一**: 使用辅助脚本初始化 conda
   ```bash
   source setup_conda.sh
   bash deploy.sh
   ```

2. **方法二**: 手动初始化 conda
   ```bash
   # 如果使用 Miniconda
   source ~/miniconda3/etc/profile.d/conda.sh
   
   # 如果使用 Anaconda
   source ~/anaconda3/etc/profile.d/conda.sh
   
   # 然后运行部署脚本
   bash deploy.sh
   ```

3. **方法三**: 手动添加到 PATH
   ```bash
   export PATH=$HOME/miniconda3/bin:$PATH
   bash deploy.sh
   ```

脚本会自动：
1. 检查 conda 是否安装（自动查找多个常见位置）
2. 初始化 conda 环境
3. 创建或更新 conda 环境
4. 安装所有依赖
5. 验证关键包安装
6. 创建必要的目录

### 方法二：手动使用 Conda

```bash
# 1. 创建环境（从 environment.yml）
conda env create -n pytorch_env -f environment.yml

# 2. 激活环境
conda activate pytorch_env

# 3. 验证安装
python -c "import torch; print(torch.__version__)"
```

### 方法三：仅使用 Pip（不推荐，可能缺少系统依赖）

```bash
# 1. 创建虚拟环境
python3.9 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt
```

**注意**: 仅使用 pip 可能无法安装某些系统级依赖（如 PyTorch 的 CUDA 支持），建议使用 conda。

## 服务器部署步骤

### 1. 准备服务器环境

确保服务器已安装：
- Anaconda 或 Miniconda
- Git（如果需要从仓库克隆）

### 2. 上传项目文件

```bash
# 方式一：使用 git
git clone <repository_url>
cd backup_for_e2e

# 方式二：使用 scp 上传
scp -r /local/path/to/backup_for_e2e user@server:/path/to/destination
```

### 3. 运行部署脚本

```bash
cd /path/to/backup_for_e2e
bash deploy.sh
```

### 4. 验证部署

```bash
# 激活环境
conda activate pytorch_env

# 测试导入关键模块
python -c "import torch; import numpy; import pandas; print('环境配置成功！')"

# 运行示例命令
python main_atom.py train -c yamls/atom/h_test.yaml --runner Simple
```

## 环境配置说明

### Conda 环境文件 (environment.yml)

包含：
- Conda 包（通过 conda 安装）
- Pip 包（通过 pip 安装）

主要频道：
- `pytorch` - PyTorch 相关包
- `mosek` - MOSEK 优化求解器
- `conda-forge` - 社区维护的包
- `defaults` - Anaconda 默认频道

### Pip 依赖文件 (requirements.txt)

包含所有可通过 pip 安装的 Python 包。主要用于：
- 纯 pip 环境（不推荐）
- 补充安装某些包

## 常见问题

### 1. "Bad substitution" 错误

**问题**: 使用 `sh deploy.sh` 而不是 `bash deploy.sh`

**错误信息**: `deploy.sh: 9: Bad substitution`

**解决**:
```bash
# 正确方式
bash deploy.sh

# 错误方式（不要使用）
sh deploy.sh
```

**原因**: 脚本使用了 bash 特有的语法（如 `${1:-default}`），需要使用 bash 运行。

### 2. Conda 命令未找到

**问题**: Conda 未安装或未初始化到 PATH

**错误信息**: `错误: 未找到 conda 命令`

**解决**:

**方法一**: 使用辅助脚本（推荐）
```bash
source setup_conda.sh
bash deploy.sh
```

**方法二**: 手动初始化 conda
```bash
# 如果使用 Miniconda
source ~/miniconda3/etc/profile.d/conda.sh

# 如果使用 Anaconda
source ~/anaconda3/etc/profile.d/conda.sh

# 然后运行部署脚本
bash deploy.sh
```

**方法三**: 手动添加到 PATH
```bash
# 根据实际安装路径调整
export PATH=$HOME/miniconda3/bin:$PATH
# 或
export PATH=$HOME/anaconda3/bin:$PATH

bash deploy.sh
```

**方法四**: 如果 conda 未安装，先安装
```bash
# 下载并安装 Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc

# 然后运行部署脚本
bash deploy.sh
```

### 3. Conda 环境创建失败

**问题**: 某些包版本冲突或不可用

**解决**:
```bash
# 尝试不指定版本号
conda env create -n pytorch_env -f environment.yml --no-default-packages

# 或手动安装关键包
conda create -n pytorch_env python=3.9 -y
conda activate pytorch_env
conda install pytorch torchvision torchaudio -c pytorch -y
pip install -r requirements.txt
```

### 4. PyTorch CUDA 版本不匹配

**问题**: 服务器 CUDA 版本与 PyTorch 不匹配

**解决**:
```bash
# 查看服务器 CUDA 版本
nvidia-smi

# 安装匹配的 PyTorch 版本
# 访问 https://pytorch.org/get-started/locally/ 获取正确的安装命令
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

### 5. 权限问题

**问题**: 无法创建目录或写入文件

**解决**:
```bash
# 创建必要的目录并设置权限
mkdir -p logs output checkpoints
chmod 755 logs output checkpoints
```

### 6. MOSEK 许可证

**问题**: MOSEK 需要许可证

**解决**: 
- 访问 https://www.mosek.com/products/academic-licenses/ 申请学术许可证
- 或从 environment.yml 中移除 mosek 相关依赖（如果不需要）

## 项目结构

部署后，项目应包含以下目录：

```
backup_for_e2e/
├── atom/              # Atom 模块
├── rama/              # Rama 模块
├── sig2hold/          # Sig2Hold 模块
├── usim/              # USim 模块
├── yamls/             # 配置文件
├── logs/              # 日志目录（自动创建）
├── output/            # 输出目录（自动创建）
├── checkpoints/       # 检查点目录（自动创建）
├── environment.yml    # Conda 环境配置
├── requirements.txt   # Pip 依赖
├── deploy.sh          # 部署脚本
└── README.md          # 项目说明
```

## 使用示例

部署完成后，可以运行：

```bash
# 激活环境
conda activate pytorch_env

# 1. 运行 usim
python usim/usim.py -c yamls/usim/usim.yaml --log ./logs/usim.log

# 2. 运行 rama
python main_rama.py sample.yaml --log-level DEBUG

# 3. 运行 atom (训练)
python main_atom.py train -c yamls/atom/h_test.yaml --runner Simple

# 4. 运行 atom (预测)
python main_atom.py predict -c yamls/atom/h_pred.yaml --runner Simple

# 5. 运行 pipeline
python pipeline/pipeline.py -c yamls/pipeline/pipeline_linux.yaml --start_date=20100101 --end_date=20250109
```

## 更新环境

如果项目依赖有更新：

```bash
# 更新 conda 环境
conda env update -n pytorch_env -f environment.yml --prune

# 更新 pip 包
conda activate pytorch_env
pip install -r requirements.txt --upgrade
```

## 联系支持

如遇到部署问题，请检查：
1. Conda/Python 版本是否正确
2. 网络连接是否正常（下载包需要）
3. 服务器磁盘空间是否充足
4. 查看日志文件了解详细错误信息
