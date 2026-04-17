"""
实时行情测试：订阅沪深300指数 (000300.SH) 并打印最新快照。
需要 QMT 客户端已登录且开启数据下载。
"""
from xtquant import xtdata
import time

# 订阅 沪深300 指数行情 (代码 000300.SH)
stock_code = '000300.SH'
xtdata.subscribe_whole_quote([stock_code])

# 给一点时间等待数据推送
time.sleep(2)

# 获取并打印最新快照
res = xtdata.get_full_tick([stock_code])
print(f'\n--- 实时行情测试 ---')
print(f'代码: {stock_code}')
if res and stock_code in res:
    print(f'最新价: {res[stock_code]["lastPrice"]}')
    print(f'成交额: {res[stock_code]["amount"]}')
else:
    print('未能获取到行情，请确认 QMT 客户端是否已登录且开启了数据下载。')
