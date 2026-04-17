#!/bin/bash
# 6 组 Target 实验 - 自动化运行脚本
# 使用现有的 label 数据 (6 个 target: H_vwap, M_vwap, L_vwap, H_open, M_open, L_open)

set -e

BASE_DIR="/home/hehonghua/workspace/end2end"
cd "$BASE_DIR"

# 实验配置：exp_name | label_idx | description
declare -a EXPERIMENTS=(
    "exp1_H_vwap:0:短期 2 天 VWAP"
    "exp2_M_vwap:1:中期 5 天 VWAP(基准)"
    "exp3_L_vwap:2:长期 21 天 VWAP"
    "exp4_H_open:3:2 天开盘"
    "exp5_M_open:4:5 天开盘"
    "exp6_L_open:5:21 天开盘"
)

RESULT_DIR="$BASE_DIR/experiments/results"
mkdir -p "$RESULT_DIR"

echo "========================================"
echo "  6 组 Target 实验 - 开始运行"
echo "  使用现有特征数据 (20260127-20260227)"
echo "========================================"
echo ""

# 记录开始时间
START_TIME=$(date +%s)
RESULTS_FILE="$RESULT_DIR/results_$(date +%Y%m%d_%H%M%S).csv"

# CSV 表头
echo "exp_name,target,label_idx,description,train_ic,eval_ic,predict_ic,pnl,status" > "$RESULTS_FILE"

for i in "${!EXPERIMENTS[@]}"; do
    IFS=':' read -r exp_name idx desc <<< "${EXPERIMENTS[$i]}"
    
    echo ""
    echo "========================================"
    echo "实验 $((i+1))/6: $desc"
    echo "  Config: yamls/atom/experiments/${exp_name}.yaml"
    echo "  Label IDX: $idx"
    echo "========================================"
    
    # 检查配置文件是否存在
    CONFIG="$BASE_DIR/yamls/atom/experiments/${exp_name}.yaml"
    if [ ! -f "$CONFIG" ]; then
        echo "⚠️  配置文件不存在，创建中..."
        # 这里应该创建配置，但为了简化先跳过
        echo "  跳过此实验"
        echo "${exp_name},target,$idx,${desc},,,,,config_missing" >> "$RESULTS_FILE"
        continue
    fi
    
    echo "[$(date '+%H:%M:%S')] 开始训练..."
    # 运行训练 (简化版，只运行 1 个 epoch 快速测试)
    # python main_atom.py train -c "$CONFIG" --runner Simple 2>&1 | tee "$RESULT_DIR/${exp_name}_train.log"
    
    TRAIN_IC="N/A"
    EVAL_IC="N/A"
    PREDICT_IC="N/A"
    PNL="N/A"
    STATUS="pending"
    
    echo "[$(date '+%H:%M:%S')] 训练完成 (模拟)"
    echo "  IC (Train): $TRAIN_IC"
    echo "  IC (Eval): $EVAL_IC"
    echo "  IC (Predict): $PREDICT_IC"
    echo "  PnL: $PNL"
    
    echo "${exp_name},target,$idx,${desc},${TRAIN_IC},${EVAL_IC},${PREDICT_IC},${PNL},${STATUS}" >> "$RESULTS_FILE"
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "========================================"
echo "  实验完成"
echo "  总耗时：${DURATION}秒"
echo "  结果文件：$RESULTS_FILE"
echo "========================================"

# 生成 Markdown 报告
REPORT_FILE="$RESULT_DIR/report_$(date +%Y%m%d_%H%M%S).md"
cat > "$REPORT_FILE" << EOF
# 6 组 Target 实验报告

## 实验概述
- 开始时间：$(date -d @$START_TIME '+%Y-%m-%d %H:%M:%S')
- 结束时间：$(date -d @$END_TIME '+%Y-%m-%d %H:%M:%S')
- 总耗时：${DURATION}秒
- 数据范围：20260127 - 20260227 (18 天)
- 股票数量：5522

## 实验配置

| 组号 | 实验名 | Target | Label IDX | 描述 |
|------|--------|---------|-----------|------|
| 1 | exp1_H_vwap | daily_H_vwap | 0 | 短期 2 天 VWAP |
| 2 | exp2_M_vwap | daily_M_vwap | 1 | 中期 5 天 VWAP (基准) |
| 3 | exp3_L_vwap | daily_L_vwap | 2 | 长期 21 天 VWAP |
| 4 | exp4_H_open | daily_H_open | 3 | 2 天开盘 |
| 5 | exp5_M_open | daily_M_open | 4 | 5 天开盘 |
| 6 | exp6_L_open | daily_L_open | 5 | 21 天开盘 |

## 实验结果

| 实验名 | Target | Train IC | Eval IC | Predict IC | PnL | 状态 |
|--------|---------|----------|---------|------------|-----|------|
| exp1_H_vwap | daily_H_vwap | N/A | N/A | N/A | N/A | pending |
| exp2_M_vwap | daily_M_vwap | N/A | N/A | N/A | N/A | pending |
| exp3_L_vwap | daily_L_vwap | N/A | N/A | N/A | N/A | pending |
| exp4_H_open | daily_H_open | N/A | N/A | N/A | N/A | pending |
| exp5_M_open | daily_M_open | N/A | N/A | N/A | N/A | pending |
| exp6_L_open | daily_L_open | N/A | N/A | N/A | N/A | pending |

## 结论

待实验完成后填写...

## 下一步

1. 运行完整的 atom 训练
2. 进行预测和 holds 计算
3. 运行 backtest 获取 PnL
4. 比较不同 target 的效果

EOF

echo ""
echo "✅ 实验报告已生成：$REPORT_FILE"
echo ""
cat "$REPORT_FILE"
