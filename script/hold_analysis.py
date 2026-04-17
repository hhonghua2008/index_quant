import pandas as pd

# 假设 df 是你的 DataFrame，index 为日期，columns 为股票代码，values 为权重
# df = pd.DataFrame(...)  # 你的数据

# 计算每天权重大于0的股票数量
df = pd.read_csv('stock_data/position/hold.csv', index_col = [0])

count_positive_weights = (df > 0).sum(axis=1)

# 计算每天权重的 top1, top5, top10 股票及其权重总和
top1 = df[df > 0].apply(lambda x: x.nlargest(1), axis=1)
top5 = df[df > 0].apply(lambda x: x.nlargest(5), axis=1)
top10 = df[df > 0].apply(lambda x: x.nlargest(10), axis=1)

# 获取股票名称和权重总和
top1_names = top1.idxmax(axis=1)
top1_weight_sum = top1.sum(axis=1)

top5_names = top5.apply(lambda x: x.index.tolist(), axis=1)
top5_weight_sum = top5.sum(axis=1)

top10_names = top10.apply(lambda x: x.index.tolist(), axis=1)
top10_weight_sum = top10.sum(axis=1)

# 将结果合并到一个 DataFrame
result = pd.DataFrame({
    'count_positive_weights': count_positive_weights,
    'top1_stock': top1_names,
    'top1_weight_sum': top1_weight_sum,
    'top5_stocks': top5_names,
    'top5_weight_sum': top5_weight_sum,
    'top10_stocks': top10_names,
    'top10_weight_sum': top10_weight_sum
})

print(result)
