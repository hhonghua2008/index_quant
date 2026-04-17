# 🌙 实验准备完成 - 晚安总结

**时间**: 2026-03-01 22:15
**状态**: ✅ 实验配置完成，准备运行

---

## ✅ 已完成的工作

### 1. 文档分析
- ✅ 阅读 `develop.md` 了解完整流程
- ✅ 分析 rama 模块的 target 配置结构
- ✅ 分析 atom 模块的 label idx 映射

### 2. 数据验证
- ✅ 现有 label 数据：`(18, 5522, 6)` 
  - 18 天数据 (20260127-20260227)
  - 5522 只股票
  - 6 个 target (H_vwap, M_vwap, L_vwap, H_open, M_open, L_open)
- ✅ 现有 feature 数据：`(18, 5522, 30)`
  - 30 维特征

### 3. 配置创建
- ✅ **10 组 rama 配置**: `yamls/rama/experiments/exp1-10.yaml`
- ✅ **6 组 atom 配置**: `yamls/atom/experiments/exp{1-6}_{target}.yaml`

### 4. 脚本创建
- ✅ `experiments/run_all_targets.sh` - 批量运行脚本
- ✅ `experiments/create_atom_configs.py` - 配置生成脚本

---

## 📋 实验设计

### 6 组基础实验 (可立即运行)

| # | Target | 时间窗口 | 说明 |
|---|---------|----------|------|
| 1 | daily_H_vwap | 2 天 | 短期 VWAP 收益 |
| 2 | daily_M_vwap | 5 天 | **中期基准** |
| 3 | daily_L_vwap | 21 天 | 长期趋势 |
| 4 | daily_H_open | 2 天 | 短期开盘 |
| 5 | daily_M_open | 5 天 | 中期开盘 |
| 6 | daily_L_open | 21 天 | 长期开盘 |

### 4 组进阶实验 (待实现)

| # | Target | 说明 |
|---|---------|------|
| 7 | daily_H | 2 天简单收益 |
| 8 | daily_M3 | 3 天收益 |
| 9 | daily_H_vwap | 2 天 + 行业中性 |
| 10 | daily_M_vwap | 5 天 + 动量因子 |

---

## 🚀 明早运行步骤

### 快速开始 (推荐)

```bash
cd /home/hehonghua/workspace/end2end

# 1. 运行所有 6 组实验
bash experiments/run_all_targets.sh

# 2. 查看结果
cat experiments/results/*.csv
```

### 单组测试 (调试用)

```bash
# 测试基准实验 (exp2_M_vwap)
conda run -n pytorch_env python main_atom.py train \
  -c yamls/atom/experiments/exp2_M_vwap.yaml \
  --runner Simple
```

### 查看进度

```bash
# 检查 checkpoint
ls -lht run_dir/offline/atom/checkpoint/

# 查看日志
tail -f run_dir/offline/atom/logs/exp2_M_vwap/*.log
```

---

## 📊 预期结果

### 假设验证

| Target | 预期 IC | 预期 PnL | 风险 | 推荐度 |
|--------|---------|----------|------|--------|
| H (2 天) | 高 | 高波动 | 高 | ⭐⭐⭐ |
| M (5 天) | 中 | 稳定 | 中 | ⭐⭐⭐⭐⭐ |
| L (21 天) | 低 | 低但稳 | 低 | ⭐⭐⭐⭐ |

### 评估指标

1. **IC 系列**: Train IC, Eval IC, Predict IC
2. **PnL 系列**: 总收益，年化收益，最大回撤
3. **风险系列**: Sharpe, 换手率，月度胜率

---

## 📁 关键文件

```
experiments/
├── TARGET_EXPERIMENT_PLAN.md    # 完整实验计划
├── run_all_targets.sh           # 批量运行脚本
├── create_atom_configs.py       # 配置生成器
└── results/                     # 结果输出目录

yamls/atom/experiments/
├── exp1_H_vwap.yaml ✓
├── exp2_M_vwap.yaml ✓
├── exp3_L_vwap.yaml ✓
├── exp4_H_open.yaml ✓
├── exp5_M_open.yaml ✓
└── exp6_L_open.yaml ✓
```

---

## 💡 可能的问题与解决

### 问题 1: 数据形状错误
```
Error: shape '[18, -1]' is invalid for input of size 55325
```
**解决**: 检查 metadata.json 中的 shape 配置，确保与实际数据一致

### 问题 2: 路径问题
```
FileNotFoundError: /Users/hehonghua/...
```
**解决**: 配置中已更新为 Linux 路径 `/home/hehonghua/workspace/end2end/...`

### 问题 3: 内存不足
**解决**: 减小 batch_size (配置中已设为 10240)

---

## 🌟 明早见！

实验已经全部配置好了！你只需要：

1. 运行 `bash experiments/run_all_targets.sh`
2. 等待实验完成 (约 30-60 分钟)
3. 查看 `experiments/results/*.csv` 获取结果
4. 根据 PnL 排序选择最优 target

**预期发现**:
- M (5 天) 应该是最平衡的选择
- H (2 天) 可能 IC 高但不稳定
- L (21 天) 适合低频策略

晚安！祝好梦！🌙✨

---

*准备完成时间：2026-03-01 22:15*
*准备者：AI Assistant*
