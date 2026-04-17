# index_dailybasic 实验目录

该目录从 `resource/index_base` 衍生，独立维护“指数日线 + index_dailybasic 扩展特征”实验配置。

## 运行

```bash
python pipeline/develop.py --config resource/index_dailybasic_exp/yamls/develop.yaml
```

## 说明

- `downloader.yaml` 开启 `download_index_daily_basic: true`，下载 `index_dailybasic` 到 `raw_data/daily_basic`。
- `usim.yaml` 会将 daily_basic 与 market 合并，生成估值/换手字段到 `BaseData/*.npy`。
- `rama_index_m.yaml` 与 `dump_index_m_db.yaml` 已接入新增字段并加入表达式。
- 本目录为独立配置目录，默认输出到 `run_dir/index/dailybasic_exp`。
