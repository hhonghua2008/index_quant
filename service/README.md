# 交易执行服务

支持 Futu（富途）和 Huatai（华泰 QMT），两者使用**相同交易流程**：

1. （华泰）若 sync_hold_dir 中无 hold_top.csv，轮询等待直到出现
2. 若文件存在但与 hold_dir 中一致（未更新），轮询等待直到文件变化（默认无限等待）
3. 从 hold_top.csv 读 date（最后一行），复制到 hold_dir/date/hold_top.csv
4. 根据账户资金计算目标仓位（100 股整数倍），打印结构化：股票、目标股数、账号股数、买入/卖出股数
5. 集合竞价 9:15-9:25 用涨停价(买)/跌停价(卖)先卖后买
6. 开盘 9:30 后对未成交部分撤单并以市价重报（跳过停牌股）
7. 打印成交成功和失败的结构化数据
8. **若开盘后启动**（已过 9:25）：跳过集合竞价，直接用市价下单（先卖后买）

## 项目结构

```
service/
├── main.py              # 程序入口，根据 broker 选择 futu/huatai
├── futu_trader.py       # 富途交易（与 Huatai 流程一致）
├── huatai_trader.py     # 华泰 QMT 交易
├── FutuClient.py        # 富途客户端
├── FutuWrapper.py       # 富途 API 封装
├── Config.py            # 配置（可选，当前主要用 YAML 直接加载）
└── yamls/service/service.yaml  # 配置文件
```

## 配置

编辑 `yamls/service/service.yaml`：

```yaml
broker: "futu"  # 或 "huatai"

common:
  data_dir: "/path/to/run_dir/offline"
  date: null

futu:
  host: "127.0.0.1"
  port: 11111
  market: "CN"
  trd_env: "SIMULATE"
  hold_top_path: null  # null 时从 data_dir/date/holds/hold_top.csv 推导
  position_ratio: 1.0
  min_trade_amount: 2000

huatai:
  path: "C:/迅投极速策略交易系统/userdata_mini"
  session_id: 123456
  account_id: "你的资金账号"
  sync_hold_dir: null  # 云端同步目录，含 hold_top.csv，date 从文件最后一行读取
  hold_dir: null       # 本地目录，复制后为 hold_dir/date/hold_top.csv
  position_ratio: 1.0
  min_trade_amount: 2000
```

## 使用方法

```bash
# 单次运行
python -m service.main --config yamls/service/service.yaml --date 20260127

# 测试模式（不等待集合竞价/开盘，仅计算目标与买卖列表）
python -m service.main --config yamls/service/service.yaml --skip-wait

# 默认无限等待 hold_top.csv 出现；--wait-sync 0 不等待，--wait-sync 300 最多等 300 秒
python -m service.main --config yamls/service/service.yaml
```

## 持仓文件

hold_top.csv 格式：index 为日期，columns 为股票代码，值为权重。取最后一行作为当日目标。

默认路径：`data_dir/date/holds/hold_top.csv`

## 注意事项

- **动态加载**：broker=futu 时仅加载 futu-api（不加载 xtquant）；broker=huatai 时仅加载 xtquant（不加载 futu-api）
- **Futu**：需先启动 OpenD 服务；若遇 `Descriptors cannot be created directly`，执行 `pip install "protobuf<=3.20.3"`
- **Huatai**：仅支持 Windows，需先启动 MiniQMT 并登录
