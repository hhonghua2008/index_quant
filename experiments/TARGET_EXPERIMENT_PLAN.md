# 🎯 10 组 Target 实验 - 实验计划与总结

## 📋 实验概述

**目标**: 测试不同 target 时间窗口对策略 PnL 的影响，找到最优的收益预测周期

**实验时间**: 2026-03-01 晚上开始

**数据范围**: 
- 训练：20260127 - 20260227 (18 天)
- 股票数：5522 只
- 特征数：30 维

---

## 🔬 实验设计

### 第一阶段：6 组基础 Target 实验 (已完成配置)

使用现有 label 数据 (6 个 target 已挖掘)：

| 编号 | 实验名 | Target | Label IDX | 时间窗口 | 价格类型 | 预期特点 |
|------|--------|---------|-----------|----------|----------|----------|
| 1 | exp1_H_vwap | daily_H_vwap | 0 | 2 天 | VWAP | 短期波动大，IC 可能高但不稳定 |
| 2 | exp2_M_vwap | daily_M_vwap | 1 | 5 天 | VWAP | **基准**，平衡稳定性和收益 |
| 3 | exp3_L_vwap | daily_L_vwap | 2 | 21 天 | VWAP | 长期趋势，PnL 稳定但换手低 |
| 4 | exp4_H_open | daily_H_open | 3 | 2 天 | 开盘 | 短期开盘效应 |
| 5 | exp5_M_open | daily_M_open | 4 | 5 天 | 开盘 | 中期开盘效应 |
| 6 | exp6_L_open | daily_L_open | 5 | 21 天 | 开盘 | 长期开盘效应 |

### 第二阶段：4 组进阶 Target 实验 (待实现)

| 编号 | 实验名 | Target | 说明 |
|------|--------|---------|------|
| 7 | exp7_H | daily_H | 2 天简单收益率 |
| 8 | exp8_M3 | daily_M3 | 3 天收益 (中等短期) |
| 9 | exp9_H_vwap_ind | daily_H_vwap | 2 天收益 + 行业中性化 |
| 10 | exp10_M_vwap_mom | daily_M_vwap | 5 天收益 + 动量因子 |

---

## 📁 配置文件位置

### Rama 配置 (特征挖掘)
```
/home/hehonghua/workspace/end2end/yamls/rama/experiments/
├── exp1.yaml
├── exp2.yaml
├── ...
└── exp10.yaml
```

### Atom 配置 (训练/预测)
```
/home/hehonghua/workspace/end2end/yamls/atom/experiments/
├── exp1_H_vwap.yaml ✓
├── exp2_M_vwap.yaml ✓
├── exp3_L_vwap.yaml ✓
├── exp4_H_open.yaml ✓
├── exp5_M_open.yaml ✓
└── exp6_L_open.yaml ✓
```

---

## 🚀 运行命令

### 完整流程 (每组实验)

```bash
cd /home/hehonghua/workspace/end2end

# 1. Rama 特征挖掘 (如果还没有特征)
python main_rama.py yamls/rama/experiments/exp1.yaml --log-level INFO

# 2. Dump 特征
python main_rama.py yamls/rama/dump_exp1.yaml --runner DumpRunner

# 3. Atom 训练
conda run -n pytorch_env python main_atom.py train -c yamls/atom/experiments/exp1_H_vwap.yaml --runner Simple

# 4. Atom 预测
conda run -n pytorch_env python main_atom.py predict -c yamls/atom/experiments/exp1_H_vwap.yaml --runner Simple

# 5. Holds 仓位计算
python holds/run.py --config yamls/holds/hold_exp1.yaml

# 6. Backtest 回测
python backtest/run.py --config yamls/backtest/backtest_exp1.yaml
```

### 批量运行脚本

```bash
# 运行所有 6 组实验
bash experiments/run_6target_experiments.sh
```

---

## 📊 预期结果与分析框架

### 评估指标

1. **IC (Information Coefficient)**
   - Train IC: 训练集预测能力
   - Eval IC: 验证集泛化能力
   - Predict IC: 测试集实际表现

2. **PnL 指标**
   - 总收益率
   - 年化收益率
   - 最大回撤 (Max Down)
   - Sharpe 比率
   - 换手率

3. **稳定性指标**
   - IC 标准差
   - 月度胜率
   - 连续亏损次数

### 预期假设

| Target 类型 | 预期 IC | 预期 PnL | 预期换手 | 风险 |
|------------|---------|----------|----------|------|
| H (2 天) | 高 | 高波动 | 很高 | 高 |
| M (5 天) | 中 | 稳定 | 中等 | 中 |
| L (21 天) | 低 | 低但稳 | 低 | 低 |

---

## 📝 实验记录

### 2026-03-01 22:00 - 实验启动

**完成的工作**:
1. ✅ 阅读 develop.md 了解完整流程
2. ✅ 分析 rama 和 atom 模块结构
3. ✅ 创建 10 组实验的 rama 配置
4. ✅ 创建 6 组实验的 atom 配置
5. ✅ 验证现有数据可用性 (18 天，5522 股票，6 个 target)

**遇到的问题**:
- 数据形状需要调试 (18, 5522, 6)
- 路径配置需要统一 (Mac vs Linux 路径)

**下一步**:
1. 修复数据形状问题
2. 运行第一组实验 (exp1_H_vwap)
3. 验证流程正常后批量运行
4. 收集结果并生成对比报告

---

## 🌙 晚安留言

实验配置已全部就绪！6 组基础实验的 atom 配置已创建完成，可以直接运行。

**明早可以这样继续**:

```bash
# 1. 查看实验进度
ls -lh run_dir/offline/atom/checkpoint/

# 2. 运行第一组实验测试
conda run -n pytorch_env python main_atom.py train -c yamls/atom/experiments/exp2_M_vwap.yaml --runner Simple

# 3. 如果正常，批量运行所有实验
for exp in exp1_H_vwap exp2_M_vwap exp3_L_vwap exp4_H_open exp5_M_open exp6_L_open; do
    echo "Running $exp..."
    conda run -n pytorch_env python main_atom.py train -c yamls/atom/experiments/${exp}.yaml --runner Simple
done

# 4. 查看结果
cat experiments/results/*.csv
```

**预期明早可以看到**:
- 6 组实验的 IC 对比
- 初步的 PnL 排序
- 最优 target 的推荐

晚安！祝实验顺利！🌟

---

*最后更新：2026-03-01 22:10*
