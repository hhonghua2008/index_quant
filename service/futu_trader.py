# -*- coding: utf-8 -*-
"""
Futu trader: Same flow as Huatai - hold_top -> target positions -> call auction sell then buy
-> after open cancel unfilled and resubmit at market price.
"""
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from config.log_utils import get_logger

from .FutuClient import FutuClient

CALL_AUCTION_START = (9, 15)
CALL_AUCTION_END = (9, 25)
MARKET_OPEN = (9, 30)
LOT_SIZE = 100
# Futu 限频：30 秒内最多 15 笔下单
ORDER_INTERVAL = 2.0


def _now_in_range(start_tuple, end_tuple):
    now = datetime.now()
    t = (now.hour, now.minute)
    return start_tuple <= t < end_tuple


def _wait_until(hour, minute, desc=""):
    while True:
        now = datetime.now()
        if (now.hour, now.minute) >= (hour, minute):
            break
        time.sleep(10)
    if desc:
        print(f"[{datetime.now()}] {desc}")


def _to_futu_code(code):
    """Convert to Futu format: SZ.000001 or SH.600000"""
    s = str(code).strip()
    if "." in s:
        parts = s.split(".")
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in ["SH", "SZ"]:
            return f"{parts[1]}.{parts[0]}"
        if parts[0] in ["SH", "SZ"] and parts[1].isdigit():
            return s
    if s.startswith("6"):
        return f"SH.{s}"
    return f"SZ.{s}"


def _from_hold_code(code):
    """Convert hold_top column (000001 or 000001.SZ) to Futu format"""
    return _to_futu_code(code)


def load_hold_top(hold_top_path):
    path = os.path.abspath(hold_top_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"hold_top file not found: {path}")
    df = pd.read_csv(path, index_col=0)
    return df.iloc[-1].to_dict()


def run_step1_target_positions(config, client, logger):
    hold_top_path = config["hold_top_path"]
    target_weights = load_hold_top(hold_top_path)
    target_weights = {k: float(v) for k, v in target_weights.items() if pd.notna(v) and float(v) > 0}

    account_info = client.wrapper.get_account_info()
    if not account_info:
        raise RuntimeError("Cannot get account info, check Futu login")
    total_asset = account_info.get("total_assets") or (account_info.get("cash", 0) + account_info.get("market_val", 0))
    position_ratio = float(config.get("position_ratio", 1.0))
    position_ratio = max(0.0, min(1.0, position_ratio))
    capital_for_position = total_asset * position_ratio

    codes = [_from_hold_code(c) for c in target_weights.keys()]
    if not codes:
        logger.info("hold_top has no valid symbols, skip")
        return {}, total_asset

    snapshot = client.wrapper.get_market_snapshot(codes)
    if not snapshot:
        logger.warning("Failed to get market snapshot")
        return {}, total_asset

    target_positions = {}
    rows = []
    for raw_code, weight in target_weights.items():
        futu_code = _from_hold_code(raw_code)
        if futu_code not in snapshot:
            logger.warning(f"No quote: {futu_code}, skip")
            continue
        last_price = snapshot[futu_code].get("last_price") or snapshot[futu_code].get("prev_close_price")
        if not last_price or last_price <= 0:
            logger.warning(f"Invalid price: {futu_code}, skip")
            continue
        value = capital_for_position * weight
        raw_shares = value / last_price
        shares = int(np.round(raw_shares / LOT_SIZE) * LOT_SIZE)
        shares = max(0, shares)
        target_positions[futu_code] = shares
        rows.append({
            "stock_code": futu_code,
            "weight": round(weight, 4),
            "last_price": round(last_price, 2),
            "target_value": round(value, 2),
            "target_shares": shares,
        })

    df = pd.DataFrame(rows)
    total_target_value = (df["last_price"] * df["target_shares"]).sum()
    logger.info("--- 1) Target positions (100-share lots) ---")
    logger.info(f"Total asset: {total_asset:.2f}  position_ratio: {position_ratio}  capital: {capital_for_position:.2f}")
    logger.info(f"\n{df.to_string(index=False)}")
    logger.info(f"Target value sum: {total_target_value:.2f}")
    logger.info(f"step1 target_positions count={len(target_positions)}")
    return target_positions, total_asset


def run_step2_buy_sell_list(config, target_positions, client, logger):
    min_amount = float(config.get("min_trade_amount", 0))
    pos_df = client.wrapper.get_positions()
    pos_dict = {}
    if not pos_df.empty and "code" in pos_df.columns:
        for _, row in pos_df.iterrows():
            code = row.get("code", "")
            if not code:
                continue
            qty = int(row.get("qty", row.get("can_sell_qty", row.get("sellable_qty", 0))) or 0)
            pos_dict[code] = qty

    # 需要处理的标的：hold_top 里的 + 当前持仓中不在 hold_top 的（不在 hold_top 就清仓）
    all_codes = set(target_positions.keys()) | set(pos_dict.keys())
    if not all_codes:
        return [], []

    snapshot = client.wrapper.get_market_snapshot(list(all_codes))
    if not snapshot:
        return [], []

    sell_list = []
    buy_list = []
    rows = []

    for code in sorted(all_codes):
        target_shares = target_positions.get(code, 0)  # 不在 hold_top 则目标为 0，清仓
        current = pos_dict.get(code, 0)
        delta = target_shares - current
        if delta == 0:
            continue
        price = snapshot.get(code, {}).get("last_price") or snapshot.get(code, {}).get("prev_close_price")
        if not price or price <= 0:
            logger.warning(f"No price {code}, skip")
            continue
        amount = abs(delta) * price
        if min_amount > 0 and amount < min_amount:
            rows.append({"stock_code": code, "action": "skip", "reason": f"amount {amount:.0f} < {min_amount}", "shares": 0})
            continue
        round_delta = int(np.round(delta / LOT_SIZE) * LOT_SIZE)
        if round_delta == 0:
            continue
        if round_delta < 0:
            sell_list.append((code, -round_delta, price))
            rows.append({"stock_code": code, "action": "sell", "shares": -round_delta, "amount": -round_delta * price})
        else:
            buy_list.append((code, round_delta, price))
            rows.append({"stock_code": code, "action": "buy", "shares": round_delta, "amount": round_delta * price})

    logger.info("--- 2) Buy/Sell list ---")
    if rows:
        logger.info(f"\n{pd.DataFrame(rows).to_string(index=False)}")
    else:
        logger.info("No diff or all filtered")
    logger.info(f"Sell {len(sell_list)} buy {len(buy_list)}")
    logger.info(f"step2 sell={len(sell_list)} buy={len(buy_list)}")
    return sell_list, buy_list


def run_step3_call_auction_orders(client, sell_list, buy_list, logger):
    now = datetime.now()
    if not _now_in_range(CALL_AUCTION_START, CALL_AUCTION_END):
        if (now.hour, now.minute) < CALL_AUCTION_START:
            _wait_until(*CALL_AUCTION_START, "Call auction, placing orders")

    submitted = []
    for code, volume, price in sell_list:
        order_id = client.place_order(code=code, price=round(price, 2), qty=volume, side="SELL")
        submitted.append(("sell", code, volume, price, order_id))
        if order_id:
            logger.info(f"call_auction sell {code} vol={volume} price={price} order_id={order_id}")
        else:
            logger.warning(f"call_auction sell failed {code}")
        time.sleep(ORDER_INTERVAL)
    for code, volume, price in buy_list:
        order_id = client.place_order(code=code, price=round(price, 2), qty=volume, side="BUY")
        submitted.append(("buy", code, volume, price, order_id))
        if order_id:
            logger.info(f"call_auction buy {code} vol={volume} price={price} order_id={order_id}")
        else:
            logger.warning(f"call_auction buy failed {code}")
        time.sleep(ORDER_INTERVAL)

    logger.info("--- 3) Call auction orders ---")
    for direction, code, vol, price, oid in submitted:
        status = "OK" if oid else "FAIL"
        logger.info(f"  {direction} {code} {vol} @{price} order_id={oid} ({status})")
    return submitted


def run_step5_summary(client, submitted, resubmitted_orders, logger, target_positions=None):
    """Query filled orders and log summary. 返回 [(stock_code, target, actual), ...]"""
    time.sleep(3)
    our_order_ids = set()
    for direction, code, volume, price, order_id in list(submitted) + list(resubmitted_orders):
        if order_id:
            our_order_ids.add(str(order_id))

    filled_rows = []
    hist_df = client.wrapper.get_today_history_orders()
    if not hist_df.empty and "order_id" in hist_df.columns:
        for _, row in hist_df.iterrows():
            oid = str(row.get("order_id", ""))
            if oid not in our_order_ids:
                continue
            dealt = int(row.get("dealt_qty", row.get("fill_qty", 0)) or 0)
            avg_price = float(row.get("dealt_avg_price", row.get("fill_avg_price", 0)) or 0)
            if dealt <= 0:
                continue
            code = str(row.get("code", ""))
            trd_side = str(row.get("trd_side", "")).upper()
            side = "sell" if "SELL" in trd_side else "buy"
            amt = dealt * avg_price
            filled_rows.append({
                "stock_code": code,
                "side": side,
                "traded_volume": dealt,
                "traded_price": round(avg_price, 2),
                "traded_amount": round(amt, 2),
            })

    logger.info("--- 5) Summary (filled) ---")
    if not filled_rows:
        logger.info("No filled orders")
    else:
        df = pd.DataFrame(filled_rows)
        logger.info(f"\n{df.to_string(index=False)}")
        buy_amt = df[df["side"] == "buy"]["traded_amount"].sum()
        sell_amt = df[df["side"] == "sell"]["traded_amount"].sum()
        buy_vol = df[df["side"] == "buy"]["traded_volume"].sum()
        sell_vol = df[df["side"] == "sell"]["traded_volume"].sum()
        logger.info(f"Buy: vol={buy_vol} amt={buy_amt:.2f} | Sell: vol={sell_vol} amt={sell_amt:.2f}")

    # 构建结构化返回：股票代码、目标仓位、实际仓位
    # 交易后强制刷新持仓缓存，避免 OpenD 缓存未同步导致 actual 显示为 0
    result = []
    if target_positions is not None:
        pos_df = client.wrapper.get_positions(refresh_cache=True)
        current_positions = {}
        if not pos_df.empty and "code" in pos_df.columns:
            for _, row in pos_df.iterrows():
                code = row.get("code", "")
                if code:
                    qty = int(row.get("qty", row.get("can_sell_qty", row.get("sellable_qty", 0))) or 0)
                    current_positions[code] = qty
        all_codes = set(target_positions.keys()) | set(current_positions.keys())
        result = [
            {"stock_code": c, "target": target_positions.get(c, 0), "actual": current_positions.get(c, 0)}
            for c in sorted(all_codes)
        ]
        if result:
            logger.info("--- 仓位结果 ---")
            logger.info(f"\n{pd.DataFrame(result).to_string(index=False)}")
    return result


def run_step4_after_open_cancel_and_resubmit(client, submitted, logger):
    """Cancel unfilled orders and resubmit at market price (ask for buy, bid for sell)."""
    _wait_until(*MARKET_OPEN, "Market open, cancel unfilled and resubmit")
    time.sleep(2)

    to_resubmit = []
    for direction, code, volume, price, order_id in submitted:
        if not order_id:
            continue
        try:
            detail = client.wrapper.query_order_detail(str(order_id))
            if not detail:
                continue
            status = str(detail.get("order_status", ""))
            filled = int(detail.get("dealt_qty", 0) or 0)
            total = int(detail.get("qty", 0) or 0)
            remain = max(0, total - filled)
            if remain <= 0:
                continue
            if status == "FILLED":
                continue
            is_sell = direction == "sell"
            to_resubmit.append((order_id, code, remain, is_sell))
        except Exception as e:
            logger.warning(f"Failed to query order {order_id}: {e}")

    for order_id, code, remain, is_sell in to_resubmit:
        client.wrapper.cancel_order(str(order_id))
        time.sleep(0.2)
    time.sleep(1)

    # Batch fetch suspension status for codes to resubmit
    codes_to_check = list({c for _, c, _, _ in to_resubmit})
    snapshot = client.wrapper.get_market_snapshot(codes_to_check) if codes_to_check else {}

    resubmitted = 0
    skipped_suspend = 0
    resubmitted_orders = []
    for order_id, code, remain, is_sell in to_resubmit:
        if snapshot.get(code, {}).get("suspension", False):
            logger.info(f"skip resubmit {code} (suspended)")
            skipped_suspend += 1
            continue
        if is_sell:
            market_price = client.get_bid_price(code)
        else:
            market_price = client.get_ask_price(code)
        if market_price is None:
            market_price = client.get_current_price(code)
        if market_price is None or market_price <= 0:
            logger.warning(f"Skip resubmit {code}: no price")
            continue
        side = "SELL" if is_sell else "BUY"
        new_id = client.place_order(code=code, price=round(market_price, 2), qty=remain, side=side)
        logger.info(f"resubmit {side} {code} {remain} @{market_price} order_id={new_id}")
        if new_id:
            resubmitted_orders.append((side.lower(), code, remain, float(market_price), new_id))
        resubmitted += 1
        time.sleep(ORDER_INTERVAL)

    logger.info("--- 4) After open: cancel & resubmit ---")
    logger.info(f"Unfilled: {len(to_resubmit)}, resubmitted: {resubmitted}, skipped(suspended): {skipped_suspend}")
    return resubmitted_orders


def run(config_dict: dict, logger=None, skip_wait: bool = False):
    """Run Futu trader with Huatai-aligned flow."""
    if logger is None:
        log_path = config_dict.get("log_path", "./logs/futu_trader.log")
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        logger = get_logger(log_path)

    futu_cfg = config_dict["futu"]
    client = FutuClient(
        market=futu_cfg.get("market", "CN"),
        host=futu_cfg.get("host", "127.0.0.1"),
        port=int(futu_cfg.get("port", 11111)),
        trd_env=futu_cfg.get("trd_env", "SIMULATE"),
        unlock_password=futu_cfg.get("unlock_password"),
        logger=logger,
    )
    if not client.login():
        raise RuntimeError("Futu login failed")

    try:
        target_positions, total_asset = run_step1_target_positions(config_dict, client, logger)
        sell_list, buy_list = run_step2_buy_sell_list(config_dict, target_positions, client, logger)

        if skip_wait:
            logger.info("(skip call auction and after-open steps)")
            return []

        submitted = run_step3_call_auction_orders(client, sell_list, buy_list, logger)
        resubmitted = run_step4_after_open_cancel_and_resubmit(client, submitted, logger)
        result = run_step5_summary(client, submitted, resubmitted or [], logger, target_positions)
        logger.info("--- Done ---")
        return result
    finally:
        client.logout()
