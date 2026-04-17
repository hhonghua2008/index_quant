import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tushare as ts
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from config.env_utils import require_tushare_token

ts.set_token(require_tushare_token())
pro = ts.pro_api()

index_code = '000905.SH'
#df = pro.index_weight(index_code='000300.SZ', start_date='20250101', end_date='20250115')
df = pro.fina_indicator_vip(start_date = '20250101', end_date = '20250415')
print(df.shape)
print(df)
