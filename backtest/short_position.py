#!/usr/bin/env python3
"""
在 qlib.backtest.position 上注册 ShortablePosition：允许无多头持仓时卖出开空（amount<0），
买入可平空；市值按 amount*price 累计（空头为负贡献）。
"""
from __future__ import annotations

_registered = False


def register_shortable_position() -> None:
    global _registered
    if _registered:
        return
    from qlib.backtest import position as pos_mod

    Base = pos_mod.Position

    class ShortablePosition(Base):
        """支持负持仓（做空）的 Position；多头逻辑与 qlib Position 一致。"""

        def _apply_sell_cash(self, trade_val: float, cost: float) -> None:
            new_cash = trade_val - cost
            if self._settle_type == self.ST_CASH:
                self.position["cash_delay"] += new_cash
            elif self._settle_type == self.ST_NO:
                self.position["cash"] += new_cash
            else:
                raise NotImplementedError(f"This type of input is not supported")

        def _sell_stock(self, stock_id, trade_val, cost, trade_price):
            trade_amount = trade_val / trade_price
            if stock_id not in self.position:
                self._init_stock(stock_id=stock_id, amount=-trade_amount, price=trade_price)
                self._apply_sell_cash(trade_val, cost)
                return

            cur = self.position[stock_id]["amount"]
            if cur > 1e-8:
                return super()._sell_stock(stock_id, trade_val, cost, trade_price)

            if cur < -1e-8:
                self.position[stock_id]["amount"] -= trade_amount
                self.position[stock_id]["price"] = trade_price
                self._apply_sell_cash(trade_val, cost)
                return

            self.position[stock_id]["amount"] = -trade_amount
            self.position[stock_id]["price"] = trade_price
            self._apply_sell_cash(trade_val, cost)

        def _buy_stock(self, stock_id, trade_val, cost, trade_price):
            trade_amount = trade_val / trade_price
            if stock_id not in self.position:
                return super()._buy_stock(stock_id, trade_val, cost, trade_price)

            cur = self.position[stock_id]["amount"]
            if cur >= -1e-8:
                return super()._buy_stock(stock_id, trade_val, cost, trade_price)

            new_amt = cur + trade_amount
            self.position["cash"] -= trade_val + cost
            if new_amt > 1e-8:
                self.position[stock_id]["amount"] = new_amt
                self.position[stock_id]["price"] = trade_price
            elif new_amt >= -1e-8:
                self._del_stock(stock_id)
            else:
                self.position[stock_id]["amount"] = new_amt
                self.position[stock_id]["price"] = trade_price

    pos_mod.ShortablePosition = ShortablePosition
    _registered = True
