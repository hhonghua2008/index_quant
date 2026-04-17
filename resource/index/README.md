# 指数官方日线窄宇宙（`resource/index`）

**数据对象**：Tushare `index_daily` 的指数 `ts_code`（如 `000300.SH`），**不是**场内 ETF 基金代码。语义上直接对应「指数涨跌 / 一类 Beta」；执行层若改用 ETF，需在下单侧单独映射。

窄宇宙：在 `yamls/downloader.yaml` 的 `index_ts_codes` 中配置；标签为多期限 VWAP 收益；Atom 使用线性回归；Holds 使用 `SignedIndexRegressionStrategy`（截面去均值后 \(\sum|w|=1\)）。

## 前置

- 项目根目录执行所有命令。
- 环境变量 `TUSHARE_TOKEN`（见 `config/env_utils.py`）。
- **单独 raw 目录**：`resource/index/yamls/downloader.yaml` 中 `raw_data_path` 勿与全市场 `raw_data` 混用。

## 总控与一键执行

develop 形总控：`resource/index/yamls/develop.yaml`。

运行目录：`<base_dir>/<predict_end_date>/`，其下含 `raw_data`、`usim`、`features`、`rama`、`atom`、`holds` 等；staging 配置在 `<日期目录>/yamls/`。

```bash
python pipeline/index_run.py
python pipeline/index_run.py --date 20251231 all
python pipeline/index_run.py -c /path/to/develop.yaml downloader
```

## 分步说明（与自动 `steps` 一致）

1. **downloader**：`index_daily` → `raw_data/market/YYYY/MM/DD/*.txt`
2. **usim**：`etf_mode: true`（行业/成分占位；等权 `weight.npy`）
3. **rama_label / rama_dump**：`dump_index_label.yaml`、`dump_index_m*.yaml`
4. **patch_atom**：`resource/index/scripts/patch_atom_shapes.py`
5. **atom_train / atom_predict**：`experiment_id: atom_index` → `atom_index.csv`
6. **holds / backtest**

## 配置修改

- **指数列表**：`yamls/downloader.yaml` → `index_ts_codes`（若某代码无权限或为空，删除或更换）。
- **无挖掘**：从 `steps` 去掉 `rama_mine`，并将 `rama.features[].dump_template` 改为 `dump_index_m.yaml`。
- **特征维数**：改 `dump_index_m.yaml` 的 `expressions` 后需重 dump 并运行 `patch_atom_shapes.py`。

## 执行层说明

`hold_top.csv` 中**负权重**表示相对做空/融券目标；实盘融券需单独对接。
