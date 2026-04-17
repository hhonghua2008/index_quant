# 10 组 Target 实验配置 - 测试不同时间窗口的收益预测

## 实验说明
- target 命名规则：daily_{H|M|L}_{open|vwap|close}
  - H: 2天收益率, M: 5天收益率, L: 21 天收益率
- atom 中 label idx: daily_H_vwap=0, daily_M_vwap=1, daily_L_vwap=2

## 10 组实验配置

| 组号 | rama target | atom label_idx | 说明 |
|------|-------------|----------------|------|
| 1 | daily_H_vwap | 0 | 短期 2 天收益（快进快出） |
| 2 | daily_M_vwap | 1 | 中期 5 天收益（基准） |
| 3 | daily_L_vwap | 2 | 长期 21 天收益（趋势） |
| 4 | daily_H_open | 0 | 2 天开盘收益 |
| 5 | daily_M_open | 1 | 5 天开盘收益 |
| 6 | daily_L_open | 2 | 21 天开盘收益 |
| 7 | daily_H | 0 | 2 天简单收益 |
| 8 | daily_M3 | 1 | 3 天收益（中等短期） |
| 9 | daily_H_vwap | 0 | 2 天 + 行业中性 |
| 10 | daily_M_vwap | 1 | 5 天 + 动量因子 |

## 运行命令

```bash
# 对每组实验执行以下流程：
# 1. rama 挖掘特征
python main_rama.py yamls/rama/daily_m_exp{N}.yaml --log-level INFO

# 2. dump 特征
python main_rama.py yamls/rama/dump_daily_m_exp{N}.yaml --runner DumpRunner

# 3. atom 训练
python main_atom.py train -c yamls/atom/daily_m_exp{N}.yaml --runner Simple

# 4. atom 预测
python main_atom.py predict -c yamls/atom/daily_m_exp{N}.yaml --runner Simple

# 5. holds 计算仓位
python holds/run.py --config yamls/holds/hold_exp{N}.yaml

# 6. backtest 回测
python backtest/run.py --config yamls/backtest/backtest_exp{N}.yaml
```

## 预期结果
- 短期 target (H) 可能 IC 高但 pnl 不稳定
- 中期 target (M) 应该是最平衡的选择
- 长期 target (L) 可能 pnl 稳定但换手率低
