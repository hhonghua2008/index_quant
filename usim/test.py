import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import tushare as ts
from config.env_utils import require_tushare_token

ts.set_token(require_tushare_token())
pro = ts.pro_api()

df = pro.fina_indicator(ts_code='600000.SH')


df = pro.query('fina_indicator', ts_code='600000.SH', end_date='20251231')

df.to_csv('./finance.csv')

