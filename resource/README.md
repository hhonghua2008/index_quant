# Resource 目录说明

本目录存放各环境/场景的配置和模型，使 pipeline 流程除代码和自产数据外，仅依赖对应 resource 子目录。

## resource/huatai/

华泰 pipeline 上线配置，用于已有确定的 rama 特征、atom 模型、holds 策略后的 predict 流程。

- **yamls/**: 所有 pipeline 所需的 yaml 配置
- **models/**: atom 预测所需的模型文件（需自行放置或从训练获得）

用法：
```bash
python pipeline/pipeline.py --config resource/huatai/yamls/pipeline.yaml
```

## resource/openclaw/

OpenClaw 实验流程配置，用于确定 rama 特征、atom 模型、holds 策略的实验。

- **yamls/**: develop 流程所需的 yaml 配置
- **models/**: atom 训练产生的模型、预测所需的模型

用法：
```bash
python pipeline/develop.py --config resource/openclaw/yamls/develop.yaml
```

日期分段（参考 develop.md）：
- train: rama 挖掘、atom 训练
- eval: atom 训练验证集
- predict: rama dump 全量、atom predict、holds、backtest
