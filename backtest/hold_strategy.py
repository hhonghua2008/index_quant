#!/usr/bin/env python3
"""
HoldBasedStrategy: 从预生成的 hold 文件读取目标持仓，用于回测 PnL
- 交易日 D 的成交使用 signal 日 D-1（与 WeightStrategyBase 一致：trade_calendar shift=1）
- hold 行内：正数、负数分别归一化后乘以 hold_long_ratio / hold_short_ratio（占总资产比例）
- 负数腿为做空（需 ShortablePosition + pos_type）
"""
import copy

import numpy as np
import pandas as pd
from pathlib import Path

try:
    from qlib.contrib.strategy import WeightStrategyBase
    from qlib.backtest.decision import TradeDecisionWO
except ImportError:
    WeightStrategyBase = object
    TradeDecisionWO = None


def _usim_to_qlib(t):
    t = str(t).strip()
    if t.startswith(('SH', 'SZ', 'BJ')):
        return t
    if '.SH' in t:
        return 'SH' + t.split('.')[0]
    if '.SZ' in t:
        return 'SZ' + t.split('.')[0]
    if '.BJ' in t:
        return 'BJ' + t.split('.')[0]
    return t.replace('.', '')


class HoldBasedStrategy(WeightStrategyBase):
    """
    从 hold 文件或 DataFrame 读取目标持仓。
    hold_long_ratio / hold_short_ratio：多头、空头各自在总资产中的目标占比（权重绝对值之和）。
    """

    def __init__(
        self,
        hold_path=None,
        hold_df=None,
        risk_degree=1.0,
        hold_long_ratio=1.0,
        hold_short_ratio=0.0,
        **kwargs,
    ):
        if WeightStrategyBase is object:
            raise ImportError("qlib not installed")
        if hold_df is None and (not hold_path or not Path(hold_path).exists()):
            raise ValueError("hold_path 或 hold_df 必须提供其一且有效")
        hl = float(hold_long_ratio)
        hs = float(hold_short_ratio)
        if hl < 0 or hs < 0:
            raise ValueError("hold_long_ratio / hold_short_ratio 必须 >= 0")
        self.hold_long_ratio = hl
        self.hold_short_ratio = hs
        dummy_signal = pd.DataFrame(
            {'score': [0.0]},
            index=pd.MultiIndex.from_tuples([('2000-01-01', 'SH600000')], names=['datetime', 'instrument'])
        )
        super().__init__(signal=dummy_signal, risk_degree=risk_degree, **kwargs)
        self.hold_path = Path(hold_path) if hold_path else None
        self._hold_df = self._load_hold(hold_df)

    def _load_hold(self, hold_df=None):
        if hold_df is not None:
            df = hold_df.copy()
        else:
            df = pd.read_csv(self.hold_path, index_col=0)
        df.index = df.index.astype(int)
        df.columns = [_usim_to_qlib(c) for c in df.columns]
        return df

    def _normalize_hold_weights(self, row: pd.Series) -> dict:
        """正数、负数分别归一化，再乘以 hold_long_ratio / hold_short_ratio，得到带符号的目标权重（占总资产）。"""
        vals = {}
        for c in row.index:
            v = row[c]
            if pd.isna(v):
                continue
            fv = float(v)
            if fv == 0.0:
                continue
            vals[c] = fv

        pos = {k: v for k, v in vals.items() if v > 0}
        neg = {k: v for k, v in vals.items() if v < 0}
        out = {}
        sp = sum(pos.values())
        sn = sum(-v for v in neg.values())
        lr, sr = self.hold_long_ratio, self.hold_short_ratio
        if sp > 0 and lr > 0:
            for k, v in pos.items():
                out[k] = (v / sp) * lr
        if sn > 0 and sr > 0:
            for k, v in neg.items():
                out[k] = -((-v) / sn) * sr
        return out

    def generate_target_weight_position(self, score, current, trade_start_time, trade_end_time):
        """兼容 WeightStrategyBase；实际下单在 generate_trade_decision 中按股数实现。"""
        pred_start_time, _ = self.trade_calendar.get_step_time(
            self.trade_calendar.get_trade_step(), shift=1
        )
        pred_date_int = int(pred_start_time.strftime('%Y%m%d'))
        if pred_date_int not in self._hold_df.index:
            return {}
        row = self._hold_df.loc[pred_date_int]
        return self._normalize_hold_weights(row)

    def generate_trade_decision(self, execute_result=None):
        """按目标市值权重换算股数（空头为负股数），走 Exchange.generate_order_for_target_amount_position。"""
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_date_int = int(pred_start_time.strftime('%Y%m%d'))
        if pred_date_int not in self._hold_df.index:
            return TradeDecisionWO([], self)

        row = self._hold_df.loc[pred_date_int]
        weights = self._normalize_hold_weights(row)
        if not weights:
            return TradeDecisionWO([], self)

        current_temp = copy.deepcopy(self.trade_position)
        risk_deg = self.get_risk_degree(trade_step)
        risk_total_value = risk_deg * current_temp.calculate_value()

        amount_dict = {}
        for stock_id, w in weights.items():
            te = self.trade_exchange
            if not te.is_stock_tradable(stock_id=stock_id, start_time=trade_start_time, end_time=trade_end_time):
                continue
            if not te.is_stock_tradable(stock_id=stock_id, start_time=pred_start_time, end_time=pred_end_time):
                continue
            price = te.get_close(stock_id, start_time=pred_start_time, end_time=pred_end_time)
            if price is None:
                continue
            pf = float(price)
            if not np.isfinite(pf) or pf <= 0:
                continue
            amount_dict[stock_id] = risk_total_value * w / pf

        if not amount_dict:
            return TradeDecisionWO([], self)

        order_list = self.trade_exchange.generate_order_for_target_amount_position(
            target_position=amount_dict,
            current_position=current_temp.get_stock_amount_dict(),
            start_time=trade_start_time,
            end_time=trade_end_time,
        )
        return TradeDecisionWO(order_list, self)
