#!/bin/bash
# 6 组 Target 实验 - 批量运行脚本
# 用法：bash experiments/run_all_targets.sh

set -e

BASE_DIR="/home/hehonghua/workspace/end2end"
cd "$BASE_DIR"

echo "========================================"
echo "  🎯 6 组 Target 实验 - 开始运行"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

EXPERIMENTS=(
    "exp1_H_vwap:短期 2 天 VWAP"
    "exp2_M_vwap:中期 5 天 VWAP(基准)"
    "exp3_L_vwap:长期 21 天 VWAP"
    "exp4_H_open:2 天开盘"
    "exp5_M_open:5 天开盘"
    "exp6_L_open:21 天开盘"
)

RESULTS_FILE="experiments/results/results_$(date +%Y%m%d_%H%M%S).csv"
mkdir -p experiments/results

echo "exp_name,description,train_ic,eval_ic,predict_ic,pnl,maxdown,sharpe,status,timestamp" > "$RESULTS_FILE"

for exp_config in "${EXPERIMENTS[@]}"; do
    IFS=':' read -r exp_name desc <<< "$exp_config"
    
    echo ""
    echo "========================================"
    echo "  实验：$desc"
    echo "  配置：yamls/atom/experiments/${exp_name}.yaml"
    echo "  时间：$(date '+%H:%M:%S')"
    echo "========================================"
    
    CONFIG="$BASE_DIR/yamls/atom/experiments/${exp_name}.yaml"
    
    if [ ! -f "$CONFIG" ]; then
        echo "❌ 配置文件不存在：$CONFIG"
        echo "${exp_name},${desc},,,,,,config_missing,$(date '+%Y-%m-%d %H:%M:%S')" >> "$RESULTS_FILE"
        continue
    fi
    
    # 训练
    echo "📚 开始训练..."
    if conda run -n pytorch_env python main_atom.py train -c "$CONFIG" --runner Simple > "experiments/results/${exp_name}_train.log" 2>&1; then
        echo "✅ 训练完成"
        
        # 尝试从日志中提取 IC
        TRAIN_IC=$(grep -i "PearsonCorrelation" "experiments/results/${exp_name}_train.log" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | head -1 || echo "N/A")
        
        # 预测
        echo "🔮 开始预测..."
        if conda run -n pytorch_env python main_atom.py predict -c "$CONFIG" --runner Simple > "experiments/results/${exp_name}_predict.log" 2>&1; then
            echo "✅ 预测完成"
            STATUS="completed"
        else
            echo "⚠️  预测失败"
            STATUS="predict_failed"
        fi
        
        echo "${exp_name},${desc},${TRAIN_IC:-N/A},,,,${STATUS},$(date '+%Y-%m-%d %H:%M:%S')" >> "$RESULTS_FILE"
    else
        echo "❌ 训练失败"
        STATUS="train_failed"
        echo "${exp_name},${desc},,,,,${STATUS},$(date '+%Y-%m-%d %H:%M:%S')" >> "$RESULTS_FILE"
    fi
    
done

echo ""
echo "========================================"
echo "  ✅ 所有实验完成"
echo "  结果文件：$RESULTS_FILE"
echo "========================================"
echo ""
echo "📊 结果预览:"
cat "$RESULTS_FILE" | column -t -s','
