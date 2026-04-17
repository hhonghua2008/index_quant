1. downloader: 从 tushare 下载原始数据到 raw_data
   - 用法: python downloader/run.py -c yamls/downloader/downloader.yaml
   - 使用增量模式，默认 incremental: true
2. usim: 将 raw_data 转换为 usim 格式，供下游 rama 使用
   - 用法: python usim/run.py -c yamls/usim/usim.yaml
   - 使用增量模式，默认 incremental_transform: true
   - 可配置 raw_data_dir、usim_dir、rama_dir；未配置则默认用 base_dir 下的子目录
3. rama: 特征挖掘和特征dump工具:
  3.1 通过
    python main_rama.py yamls/rama/daily_m.yaml --log-level DEBUG
    可以针对daily_m.yaml中配置的target, 用配置中的features作为基础特征进行特征expr的挖掘。target和features都可以更改迭代；
  3.2 挖掘出特征后可以通过
    python main_rama.py yamls/rama/dump_daily_m.yaml --runner DumpRunner
    将特征dump出来，dump_daily_m.yaml中的db需要与daily_m.yaml的db配置一直，这样dump出来的expr才是daily_m.yaml挖掘出来的expr
  3.3 同样可以将label也dump出来
    python main_rama.yaml yamls/rama/dump_daily_label.yaml --runner DumpRunner
  dump的特征和label的日期需要对齐，才能在下游atom流程使用
    
4. atom: 对rama dump出来的特征和label进行模型训练和预测
  4.1 train: 
    python main_atom.py train -c yamls/atom/daily_m.yaml --runner Simple | General
    迭代时可以修改date, features, label
  4.2 predict:
    python main_atom.py predict -c yamls/atom/daily_m.yaml --runner Simple | General
    用训练出来的模型，对配置中predict section部分的数据进行predict
5. holds: 对predict出来的val进行仓位计算
    python holds/run.py --config yamls/holds/hold.yaml
    可以有TopkStrategy, TopkDropoutStrategy两种计算仓位的策略，并且可以配置是否对pred 进行rolling mean
6. backtest: 对holds进行回测，看看pnl等指标


可以迭代和实验的主要部分：
1. downloader: 从 tushare 下载更多有用的信息和字段
2. usim (transformer): 转换时计算更多有用的字段供 rama 使用
3. rama: 
  3.1 从usim中挑选有用的字段作为rama的基础特征features
  3.2 在rama/expressions/中开发编写更多的expression，供挖掘时候选
  3.3 更改target，5_1: 表示5天后到明天的return_ratio，可尝试2_1, 3_1, 4_1, ....
  3.4 多target挖掘：更改rama, 使得它支持多个target挖掘exprs, 即计算expr对多个target的ic加权
  3.5 只针对部分股票进行挖掘和优化(比如只对hs300, zz500, 或者剔除科创板等股票），可以通过mask来控制（需要usim计算好需要的mask)
  3.6 尝试其他评价指标，比如rankic等
4. atom: 
  4.1 开发更多model: 多目标加权，xgboost等等，并通过yaml对model调仓: 模型深度，神经节点数，dropout等参数
  4.2 best_metrics也可以尝试其他指标，比如只对预测值大于0的样本计算ic (IC_PLUS)， 或者rankic等
  4.3 加权训练，对正样本加权，因为最终是要选出收益率高的股票(A股只能做多）
  4.4 对多个目标进行训练，给出多个目标的pred, 供holds多目标融合
5. hold:
  5.1 多个目标加权，获得融合后的pred
  5.2 对融合后的pred进行 rolling mean
  5.3 增加其他策略，是否考虑风险等

最终评价指标：
  1. 在backtes中的pnl， maxdown，pnl越高越好，maxdown越小越好
  2. 迭代时需要对日期和数据进行拆分3段：train, eval, predict
    rama 挖掘特征时只能用train数据进行挖掘,建议用20241231之前的数据进行挖掘, dump时dump所有数据供atom使用
    atom 配置：train 与 rama相同的train相同；eval用一部分数据，eval建议20250101-20251231；predict的数据可以包括eval数据再加上一部分train eval都没有见过的数据，比如20250101-20260228的数据
    holds可以对predict的数据进行仓位计算
    backtest对predict的数据进行回测；不过分2段比较pnl, 20250101-20251231； 20260101-20260228. 2 段时间的pnl都好才是真的好


