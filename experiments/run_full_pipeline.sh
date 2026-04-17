#!/bin/bash
# 6 组 Target 实验 - 完整流程 (usim → rama → atom → holds → backtest)
# 用法：bash experiments/run_full_pipeline.sh

set -e

BASE_DIR="/home/hehonghua/workspace/end2end"
cd "$BASE_DIR"

echo "========================================"
echo "  🎯 6 组 Target 实验 - 完整流程"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

EXPERIMENTS=(
    "exp1_H_vwap:短期 2 天 VWAP:daily_H_vwap"
    "exp2_M_vwap:中期 5 天 VWAP(基准):daily_M_vwap"
    "exp3_L_vwap:长期 21 天 VWAP:daily_L_vwap"
    "exp4_H_open:2 天开盘:daily_H_open"
    "exp5_M_open:5 天开盘:daily_M_open"
    "exp6_L_open:21 天开盘:daily_L_open"
)

RESULTS_FILE="experiments/results/full_results_$(date +%Y%m%d_%H%M%S).csv"
mkdir -p experiments/results

echo "exp_name,description,target,pnl,maxdown,sharpe,status,timestamp" > "$RESULTS_FILE"

for exp_config in "${EXPERIMENTS[@]}"; do
    IFS=':' read -r exp_name desc target <<< "$exp_config"
    
    echo ""
    echo "========================================"
    echo "  实验：$desc"
    echo "  Target: $target"
    echo "  时间：$(date '+%H:%M:%S')"
    echo "========================================"
    
    # 创建独立的 run_dir
    EXP_RUN_DIR="./run_dir/offline/experiments/${exp_name}"
    mkdir -p "$EXP_RUN_DIR"
    
    # 复制并修改 develop 配置
    cat > "$EXP_RUN_DIR/develop.yaml" << EOF
# $exp_name - $desc
train_start_date: 20230101
train_end_date: 20241231
eval_start_date: 20250101
eval_end_date: 20251231
predict_start_date: 20250101
predict_end_date: 20260228
backdays: 365

base_dir: $EXP_RUN_DIR
resource_dir: resource/openclaw

usim:
  template: usim.yaml

rama:
  label:
    template: dump_label.yaml
  features:
    - name: daily_m
      mine_template: rama_${exp_name}.yaml
      dump_template: dump_daily_m.yaml
      output_dir: features/daily_m
      db_name: daily_m.db

atom:
  models:
    - name: ${exp_name}
      template: atom_${exp_name}.yaml
      model_output_dir: models
      output_dir: predictions/pred_${exp_name}
      csv_name: ${exp_name}.csv
      feature_name: fea_daily_m
      feature_dir: features/daily_m

holds:
  template: holds.yaml
  strategy: TopkDropoutStrategy
  pred_signals:
    - file: predictions/${exp_name}.csv
      weight: 1.0
  topk: 20
  n_drop: 5
  weight_method: equal

backtest:
  template: backtest.yaml
  split_date: [20251231]

steps:
  - usim
  - rama_mine
  - rama_dump
  - rama_label
  - atom_train
  - atom_predict
  - holds
  - backtest
EOF

    # 复制并修改 rama 配置
    cat > "$EXP_RUN_DIR/rama_${exp_name}.yaml" << EOF
data:
  utype: DailyUniv
  upath: $EXP_RUN_DIR/usim/
  start_date: \${train_start_date}
  end_date: \${train_end_date}
  backdays: 150
  valid: ALLEF
  device: cpu
  base_data:
    daily_H_open: return/open_ret_2d.npy
    daily_M_open: return/open_ret_5d.npy
    daily_L_open: return/open_ret_21d.npy
    daily_H_vwap: return/vwap_ret_2d.npy
    daily_M_vwap: return/vwap_ret_5d.npy
    daily_L_vwap: return/vwap_ret_21d.npy
    daily_close: BaseData/close.npy
    daily_open: BaseData/open.npy
    daily_high: BaseData/high.npy
    daily_low: BaseData/low.npy
    daily_volume: BaseData/vol.npy
    daily_ret: BaseData/close_ret.npy
    daily_vwap_ret: BaseData/vwap_ret.npy
    daily_open_ret: BaseData/open_ret.npy

sql:
  table: DailyAlphas
  options:
    database: $EXP_RUN_DIR/rama/daily_m.db
    timeout: 100
device: cpu
features:
  daily_close: daily_close
  daily_open: daily_open
  daily_high: daily_high
  daily_low: daily_low
  daily_volume: daily_volume
  daily_ret: daily_ret
  daily_vwap_ret: daily_vwap_ret
  daily_open_ret: daily_open_ret
  daily_hl: (daily_high - daily_low) / 2

groups:
  sector: torch.where(sector < 0, sector.new_tensor(0), sector + 1)
  industry: torch.where(industry< 0, industry.new_tensor(0), industry + 1)
transform:
- CsZscoreTransform
target_transform:
- CsZscoreTransform
- type: ClipTransform
  min: -100
  max: 100
target: $target
delay: 0
suggest:
  functors:
    - '*TsExtFunctor'
    - '*TsDateFunctor'
  candidates_per_round: 500
  max_height: 4
  max_alphas: 30
EOF

    # 复制并修改 atom 配置
    cat > "$EXP_RUN_DIR/atom_${exp_name}.yaml" << EOF
data:
  eval:
    batch_size: 10240
    data_type: SuperDataSet
    end_date: \${eval_end_date}
    model_path: $EXP_RUN_DIR/atom/checkpoint/${exp_name}.best.pth.tar
    sample_list:
    - label
    - fea_daily_m
    sampler:
      shuffle: false
      type: DistributedBatchSampler
    seq_len: 1
    start_date: \${eval_start_date}
    subdataset_list:
    - label:
        data_path: $EXP_RUN_DIR/features/daily_label
        data_pattern: label.npy
        data_type: mdnpy
        shape:
        - 18
        - 5522
        - 6
        subdataset_type: PlainMetaSet
    - fea_daily_m:
        data_path: $EXP_RUN_DIR/features/daily_m
        data_pattern: features.npy
        data_type: mdnpy
        shape:
        - 18
        - 5522
        - 30
        subdataset_type: PlainMetaSet
    valid: $EXP_RUN_DIR/features/daily_label/valid.npy
    window: true
  predict:
    batch_size: 10240
    data_type: SuperDataSet
    end_date: \${predict_end_date}
    export_result_dir: $EXP_RUN_DIR/atom/predictions/${exp_name}/
    model_path: $EXP_RUN_DIR/atom/checkpoint/${exp_name}.best.pth.tar
    sample_list:
    - label
    - fea_daily_m
    sampler:
      shuffle: false
      type: DistributedBatchSampler
    seq_len: 1
    start_date: \${predict_start_date}
    subdataset_list:
    - label:
        data_path: $EXP_RUN_DIR/features/daily_label
        data_pattern: label.npy
        data_type: mdnpy
        shape:
        - 18
        - 5522
        - 6
        subdataset_type: PlainMetaSet
    - fea_daily_m:
        data_path: $EXP_RUN_DIR/features/daily_m
        data_pattern: features.npy
        data_type: mdnpy
        shape:
        - 18
        - 5522
        - 30
        subdataset_type: PlainMetaSet
    valid: $EXP_RUN_DIR/features/daily_label/valid.npy
    window: true
  train:
    batch_size: 10240
    data_type: SuperDataSet
    end_date: \${train_end_date}
    sample_list:
    - label
    - fea_daily_m
    sampler:
      shuffle: true
      type: DistributedBatchSampler
    seq_len: 1
    start_date: \${train_start_date}
    subdataset_list:
    - label:
        data_path: $EXP_RUN_DIR/features/daily_label
        data_pattern: label.npy
        data_type: mdnpy
        shape:
        - 18
        - 5522
        - 6
        subdataset_type: PlainMetaSet
    - fea_daily_m:
        data_path: $EXP_RUN_DIR/features/daily_m
        data_pattern: features.npy
        data_type: mdnpy
        shape:
        - 18
        - 5522
        - 30
        subdataset_type: PlainMetaSet
    valid: $EXP_RUN_DIR/features/daily_label/valid.npy
    window: true
features:
  all_features:
  - fea_daily_m
  feature_defs:
    fea_daily_m:
      dimension: 30
      group:
      - nasnet
      - dense_feat
      idx: 6
      type: DenseFeat
labels:
  all_labels:
  - $target
  label_defs:
    $target:
      dtype: null
      idx: 0
      shape: 1
      type: RegressionLabel
main:
  checkpoint_dir: $EXP_RUN_DIR/atom/checkpoint
  checkpoint_frq: 50batch
  checkpoint_mode: dormant
  early_stop: false
  gpu_id: 0
  log_level: INFO
  logs_path: $EXP_RUN_DIR/atom/logs/${exp_name}/
  logs_schema: ttt-line:logs
  max_epochs: 5
  mode: train
  nfolder_rate: 0.1
  output_group: default
  output_path: $EXP_RUN_DIR/atom/model/${exp_name}/
  runner:
    checkpoint: StockCheckPoint
    evaluator: StockEvaluator
    preprocessor: StockPreProcessor
    tracer: StockTracer
    trainer: StockTrainer
  save_best: true
  save_best_metric: PearsonCorrelation
  target_id_to_export: 0
  tensorboard_path: $EXP_RUN_DIR/atom/tensorboard/${exp_name}
  user_tensorboard: true
  world_size: ENV_WORLD_SIZE
model:
  c_ratio: 0
  dropout_rate: 0
  embedding_type: CompactEmbedding
  hidden_units:
  - 1
  init_method: zero
  input:
  - nasnet
  input_dropout: 0
  log_feq: 10
  loss_func:
    length: 1
    type: ScaledMSELoss
  metrics:
    FlattenIC:
      avg_len: 1
    IR: {}
    LongICPlusIC:
      long_weight: 2
      rescale: true
    PearsonCorrelation:
      long_only: true
    PearsonCorrelationAll:
      avg_len: 1
  name: ${exp_name}
  optimizer:
    lr: 0.001
    type: Adam
  reduce_ratio: 0.8
  seq_len: 1
  task:
    type: Regression
    use_bias: false
  type: LinearRegression
params:
  loss_len: 1
  num_targets: 1
  reshape_metric: normal
  runner_type: normal
  seq_len: 1
  window: true
EOF

    echo "📋 配置已生成，开始运行完整流程..."
    
    # 运行 develop 流程
    if python pipeline/develop.py --config "$EXP_RUN_DIR/develop.yaml" > "experiments/results/${exp_name}_full.log" 2>&1; then
        echo "✅ 实验完成"
        STATUS="completed"
        
        # 尝试从 backtest 结果中提取指标
        BACKTEST_FILE="$EXP_RUN_DIR/backtest/results.csv"
        if [ -f "$BACKTEST_FILE" ]; then
            PNL=$(tail -1 "$BACKTEST_FILE" | cut -d',' -f2)
            MAXDOWN=$(tail -1 "$BACKTEST_FILE" | cut -d',' -f3)
            SHARPE=$(tail -1 "$BACKTEST_FILE" | cut -d',' -f4)
        else
            PNL="N/A"
            MAXDOWN="N/A"
            SHARPE="N/A"
        fi
    else
        echo "❌ 实验失败"
        STATUS="failed"
        PNL="N/A"
        MAXDOWN="N/A"
        SHARPE="N/A"
    fi
    
    echo "${exp_name},${desc},${target},${PNL},${MAXDOWN},${SHARPE},${STATUS},$(date '+%Y-%m-%d %H:%M:%S')" >> "$RESULTS_FILE"
    
done

echo ""
echo "========================================"
echo "  ✅ 所有实验完成"
echo "  结果文件：$RESULTS_FILE"
echo "========================================"
echo ""
echo "📊 结果预览:"
cat "$RESULTS_FILE" | column -t -s','
