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

## 实验配置（index_base）

下面 4 套实验配置已在 `resource/index_base/yamls/` 就绪，均基于同一条流程，仅在 Holds 策略侧做差异化，便于 A/B 对比：

- `develop_exp_baseline.yaml` + `holds_exp_baseline.yaml`
  - 基线：`TopkDropoutStrategy`，不加绝对收益过滤与风格约束。
- `develop_exp_abs_cash.yaml` + `holds_exp_abs_cash.yaml`
  - 绝对收益过滤：当 `TopK` 全部低于阈值时空仓（`absolute_filter.action: cash`）。
- `develop_exp_abs_fallback.yaml` + `holds_exp_abs_fallback.yaml`
  - 绝对收益过滤：触发后切换到 `fallback_ticker`（默认 `511880.SH`）。
- `develop_exp_abs_style.yaml` + `holds_exp_abs_style.yaml`
  - 绝对收益过滤 + 风格集中约束（`style_constraint.max_per_style`）。

### 运行命令

在项目根目录执行（按需替换配置）：

```bash
python pipeline/develop.py --config resource/index_base/yamls/develop_exp_baseline.yaml
python pipeline/develop.py --config resource/index_base/yamls/develop_exp_abs_cash.yaml
python pipeline/develop.py --config resource/index_base/yamls/develop_exp_abs_fallback.yaml
python pipeline/develop.py --config resource/index_base/yamls/develop_exp_abs_style.yaml
```

### 建议对比指标

建议固定同一 `predict_start_date/predict_end_date` 后做横向比较：

- 年化收益、Sharpe、Calmar
- 最大回撤与回撤持续期
- 空仓占比（`abs_cash` 常会抬升）
- 换手率与交易成本敏感性
- 风格约束命中统计（日志中的 `style_constraint` 汇总）

### 常见注意事项

- 实验配置中优先使用 `holds.pred_signals` 读取 `predictions/pred_index/atom_index.csv`。
- `holds_exp_*.yaml` 的 `pred_path` 设为 `null`，避免与 `pred_signals` 冲突。
- 若 `fallback_ticker` 不在预测列中，会退化为 `cash` 行为。

## index_dailybasic 扩展实验

已新增一套可直接运行的配置（从 `index_base` 衍生）：

- `yamls/develop_dailybasic_exp.yaml`
- `yamls/downloader_dailybasic_exp.yaml`
- `yamls/usim_dailybasic_exp.yaml`
- `yamls/rama_index_m_dailybasic_exp.yaml`
- `yamls/dump_index_m_db_dailybasic_exp.yaml`
- `yamls/holds_dailybasic_exp.yaml`

关键点：

- downloader 开启了 `download_index_daily_basic: true`，会调用 `index_dailybasic` 并写入 `raw_data/daily_basic`。
- usim 会把 `daily_basic` merge 到 market，并新增 `turnover_rate/pe/pe_ttm/pb/total_mv/circ_mv` 字段到 `BaseData/*.npy`。
- rama mine/dump 已接入这些字段，并加了一批估值/换手相关表达式用于实验。

运行：

```bash
python pipeline/develop.py --config resource/index_base/yamls/develop_dailybasic_exp.yaml
```
