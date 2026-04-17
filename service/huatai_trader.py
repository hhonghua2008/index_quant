# -*- coding: utf-8 -*-
"""
华泰 QMT 交易：根据 hold_top.csv 目标仓位，在集合竞价先卖后买下单，
开盘后对未成交部分撤单并以市价重报，停牌股票除外。
依赖：xtquant（需先启动 MiniQMT 并登录）、config/log_utils、yaml。
"""
import os
import sys
import argparse
import yaml
import time
from datetime import datetime

import numpy as np
import pandas as pd

# Support both direct run and import from service
_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from config.log_utils import get_logger

# xtquant (QMT)
from xtquant.xttrader import XtQuantTrader
from xtquant.xttype import StockAccount
from xtquant import xtconstant
from xtquant import xtdata

# --------------- Constants ---------------
STRATEGY_NAME = "huatai_trader"
ORDER_REMARK = "huatai_trader"
CALL_AUCTION_START = (9, 15)
CALL_AUCTION_END = (9, 25)
MARKET_OPEN = (9, 30)
LOT_SIZE = 100

ORDER_SUCCEEDED = 56
ORDER_PART_SUCC = 55
ORDER_CANCELED = 54
ORDER_JUNK = 57
ORDER_REPORTED = 50
ORDER_PART_CANCEL = 53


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


def normalize_stock_code(code):
    s = str(code).strip()
    if "." in s:
        return s
    if s.startswith("6"):
        return f"{s}.SH"
    return f"{s}.SZ"


def get_market_from_code(stock_code):
    if stock_code.endswith(".SH"):
        return xtconstant.SH_MARKET
    return xtconstant.SZ_MARKET


def _tick_last_price(tick):
    if tick is None:
        return None
    if hasattr(tick, "get"):
        return tick.get("lastPrice")
    return getattr(tick, "lastPrice", None)


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_hold_top(hold_top_path):
    path = os.path.abspath(hold_top_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"hold_top file not found: {path}")
    df = pd.read_csv(path, index_col=0)
    return df.iloc[-1].to_dict()


def run_step1_target_positions(config, acc, xt_trader, logger):
    hold_top_path = config["hold_top_path"]
    target_weights = load_hold_top(hold_top_path)
    target_weights = {k: float(v) for k, v in target_weights.items() if pd.notna(v) and float(v) > 0}

    asset = xt_trader.query_stock_asset(acc)
    if not asset:
        raise RuntimeError("Cannot get asset, check QMT login and account")
    total_asset = getattr(asset, "total_asset", None) or (getattr(asset, "cash", 0) + getattr(asset, "market_value", 0))
    position_ratio = float(config.get("position_ratio", 1.0))
    position_ratio = max(0.0, min(1.0, position_ratio))
    capital_for_position = total_asset * position_ratio

    codes = [normalize_stock_code(c) for c in target_weights.keys()]
    if not codes:
        logger.info("hold_top has no valid symbols, skip")
        return {}, total_asset

    xtdata.subscribe_whole_quote(codes)
    time.sleep(1)
    ticks = xtdata.get_full_tick(codes)

    target_positions = {}
    rows = []
    for raw_code, weight in target_weights.items():
        code = normalize_stock_code(raw_code)
        if code not in ticks or ticks[code] is None:
            logger.warning(f"No quote: {code}, skip")
            continue
        last_price = _tick_last_price(ticks[code])
        if not last_price or last_price <= 0:
            logger.warning(f"Invalid price: {code}, skip")
            continue
        value = capital_for_position * weight
        raw_shares = value / last_price
        shares = int(np.round(raw_shares / LOT_SIZE) * LOT_SIZE)
        shares = max(0, shares)
        target_positions[code] = shares
        rows.append({
            "stock_code": code,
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


def run_step2_buy_sell_list(config, target_positions, total_asset, acc, xt_trader, logger):
    min_amount = float(config.get("min_trade_amount", 0))
    positions = xt_trader.query_stock_positions(acc) or []
    pos_dict = {p.stock_code: p.volume for p in positions}

    # 需要处理的标的：hold_top 里的 + 当前持仓中不在 hold_top 的（不在 hold_top 就清仓）
    all_codes = list(set(target_positions.keys()) | set(pos_dict.keys()))
    if not all_codes:
        return [], []

    xtdata.subscribe_whole_quote(all_codes)
    time.sleep(0.5)
    ticks = xtdata.get_full_tick(all_codes)

    sell_list = []
    buy_list = []
    rows = []

    for code in sorted(all_codes):
        target_shares = target_positions.get(code, 0)  # 不在 hold_top 则目标为 0，清仓
        current = pos_dict.get(code, 0)
        delta = target_shares - current
        if delta == 0:
            continue
        tick = ticks.get(code)
        price = _tick_last_price(tick) if tick else 0
        if price is None or price <= 0:
            logger.warning(f"No price {code}, skip")
            continue
        amount = abs(delta) * price
        if min_amount > 0 and amount < min_amount:
            delta = 0
            rows.append({"stock_code": code, "action": "skip", "reason": f"amount {amount:.0f} < {min_amount}", "shares": 0})
            continue
        round_delta = int(np.round(delta / LOT_SIZE) * LOT_SIZE)
        if round_delta == 0:
            continue
        if round_delta < 0:
            sell_list.append((code, -round_delta, price))
            rows.append({
                "stock_code": code, "action": "sell",
                "target_shares": target_shares, "account_shares": current, "trade_shares": -round_delta,
                "amount": -round_delta * price
            })
        else:
            buy_list.append((code, round_delta, price))
            rows.append({
                "stock_code": code, "action": "buy",
                "target_shares": target_shares, "account_shares": current, "trade_shares": round_delta,
                "amount": round_delta * price
            })

    # 结构化输出：买入股票，目标股数，账号股数，买入/卖出股数
    logger.info("--- 2) Buy/Sell list (结构化) ---")
    struct_rows = []
    for r in rows:
        if r["action"] == "skip":
            struct_rows.append({"股票": r["stock_code"], "目标股数": "-", "账号股数": "-", "买入/卖出股数": "skip"})
        else:
            struct_rows.append({
                "股票": r["stock_code"], "目标股数": r.get("target_shares", "-"),
                "账号股数": r.get("account_shares", "-"), "买入/卖出股数": r.get("trade_shares", "-")
            })
    if struct_rows:
        logger.info(f"\n{pd.DataFrame(struct_rows).to_string(index=False)}")
    else:
        logger.info("No diff or all filtered")
    logger.info(f"Sell {len(sell_list)} buy {len(buy_list)}")
    return sell_list, buy_list


def run_step3_call_auction_orders(acc, xt_trader, sell_list, buy_list, logger):
    """集合竞价用涨停价(买)/跌停价(卖)下单，先卖后买"""
    now = datetime.now()
    if not _now_in_range(CALL_AUCTION_START, CALL_AUCTION_END):
        if (now.hour, now.minute) < CALL_AUCTION_START:
            _wait_until(*CALL_AUCTION_START, "Call auction, placing orders (limit price)")
    submitted = []
    # 先卖后买
    for code, volume, fallback_price in sell_list:
        price = _get_limit_price(code, is_buy=False) or fallback_price  # 跌停价
        order_id = xt_trader.order_stock(
            acc, code, xtconstant.STOCK_SELL, volume,
            xtconstant.FIX_PRICE, round(float(price), 2), STRATEGY_NAME, ORDER_REMARK
        )
        submitted.append(("sell", code, volume, price, order_id))
        if order_id and order_id > 0:
            logger.info(f"call_auction sell {code} vol={volume} price={price} (跌停) order_id={order_id}")
        else:
            logger.warning(f"call_auction sell failed {code} order_id={order_id}")
    for code, volume, fallback_price in buy_list:
        price = _get_limit_price(code, is_buy=True) or fallback_price  # 涨停价
        order_id = xt_trader.order_stock(
            acc, code, xtconstant.STOCK_BUY, volume,
            xtconstant.FIX_PRICE, round(float(price), 2), STRATEGY_NAME, ORDER_REMARK
        )
        submitted.append(("buy", code, volume, price, order_id))
        if order_id and order_id > 0:
            logger.info(f"call_auction buy {code} vol={volume} price={price} (涨停) order_id={order_id}")
        else:
            logger.warning(f"call_auction buy failed {code} order_id={order_id}")

    logger.info("--- 3) Call auction orders (限价) ---")
    for direction, code, vol, price, oid in submitted:
        status = "OK" if (oid and oid > 0) else "FAIL"
        logger.info(f"  {direction} {code} {vol} @{price} order_id={oid} ({status})")
    return submitted


def _get_limit_price(stock_code, is_buy):
    """获取涨停价(买)或跌停价(卖)，用于集合竞价限价单"""
    try:
        detail = xtdata.get_instrument_detail(stock_code, False)
        if detail is None:
            return None
        if is_buy:
            return detail.get("UpStopPrice")  # 涨停价
        return detail.get("DownStopPrice")  # 跌停价
    except Exception:
        return None


def _is_stock_suspended(stock_code):
    try:
        # 尝试获取股票报价来判断是否停牌
        xtdata.subscribe_whole_quote([stock_code])
        time.sleep(0.1)
        ticks = xtdata.get_full_tick([stock_code])
        if stock_code in ticks and ticks[stock_code] is not None:
            last_price = _tick_last_price(ticks[stock_code])
            # 如果有价格且价格大于0，说明股票正常交易
            if last_price is not None and last_price > 0:
                return False
        # 其他情况（没有报价、价格为0或负数）视为停牌
        return True
    except Exception as e:
        # 异常情况下默认视为未停牌，避免因API问题导致无法下单
        return False


def run_step4_market_orders_direct(acc, xt_trader, sell_list, buy_list, logger):
    """开盘后或已过集合竞价时，直接用市价下单（先卖后买）"""
    submitted = []
    for code, volume, _ in sell_list:
        if _is_stock_suspended(code):
            logger.info(f"skip sell {code} (suspended)")
            continue
        price_type = xtconstant.MARKET_SZ_CONVERT_5_CANCEL if ".SZ" in code else xtconstant.MARKET_SH_CONVERT_5_CANCEL
        order_id = xt_trader.order_stock(acc, code, xtconstant.STOCK_SELL, volume, price_type, 0, STRATEGY_NAME, ORDER_REMARK)
        submitted.append(("sell", code, volume, order_id))
        logger.info(f"market sell {code} vol={volume} order_id={order_id}")
    for code, volume, _ in buy_list:
        if _is_stock_suspended(code):
            logger.info(f"skip buy {code} (suspended)")
            continue
        price_type = xtconstant.MARKET_SZ_CONVERT_5_CANCEL if ".SZ" in code else xtconstant.MARKET_SH_CONVERT_5_CANCEL
        order_id = xt_trader.order_stock(acc, code, xtconstant.STOCK_BUY, volume, price_type, 0, STRATEGY_NAME, ORDER_REMARK)
        submitted.append(("buy", code, volume, order_id))
        logger.info(f"market buy {code} vol={volume} order_id={order_id}")
    logger.info("--- 市价直接下单（先卖后买）---")
    for direction, code, vol, oid in submitted:
        status = "OK" if (oid and oid > 0) else "FAIL"
        logger.info(f"  {direction} {code} {vol} order_id={oid} ({status})")
    
    # 等待API返回成交结果
    logger.info("等待API返回成交结果...")
    import time
    time.sleep(3)


def run_step4_after_open_cancel_and_resubmit(acc, xt_trader, logger):
    _wait_until(*MARKET_OPEN, "Market open, cancel unfilled and resubmit")
    time.sleep(2)
    orders = xt_trader.query_stock_orders(acc, cancelable_only=False) or []
    our_orders = [o for o in orders if getattr(o, "order_remark", "") == ORDER_REMARK or getattr(o, "strategy_name", "") == STRATEGY_NAME]

    to_resubmit = []
    for o in our_orders:
        status = getattr(o, "order_status", 255)
        if status == ORDER_SUCCEEDED:
            continue
        traded = getattr(o, "traded_volume", 0) or 0
        total = getattr(o, "order_volume", 0) or 0
        remain = max(0, total - traded)
        if remain <= 0:
            continue
        order_type = getattr(o, "order_type", None)
        is_sell = order_type == xtconstant.STOCK_SELL
        to_resubmit.append((o.order_id, o.stock_code, remain, is_sell, getattr(o, "order_sysid", ""), getattr(o, "account_type", 0)))

    for order_id, stock_code, remain, is_sell, order_sysid, _ in to_resubmit:
        market = get_market_from_code(stock_code)
        if order_sysid:
            xt_trader.cancel_order_stock_sysid(acc, market, order_sysid)
        else:
            xt_trader.cancel_order_stock(acc, order_id)
        time.sleep(0.2)
    time.sleep(1)
    resubmitted = 0
    skipped_suspend = 0
    for order_id, stock_code, remain, is_sell, _, _ in to_resubmit:
        if _is_stock_suspended(stock_code):
            logger.info(f"skip resubmit {stock_code} (suspended)")
            skipped_suspend += 1
            continue
        otype = xtconstant.STOCK_SELL if is_sell else xtconstant.STOCK_BUY
        price_type = xtconstant.MARKET_SZ_CONVERT_5_CANCEL if ".SZ" in stock_code else xtconstant.MARKET_SH_CONVERT_5_CANCEL
        new_id = xt_trader.order_stock(acc, stock_code, otype, remain, price_type, 0, STRATEGY_NAME, ORDER_REMARK)
        logger.info(f"resubmit {'sell' if is_sell else 'buy'} {stock_code} {remain} market order_id={new_id}")
        resubmitted += 1

    logger.info("--- 4) After open: cancel & resubmit ---")
    logger.info(f"Unfilled: {len(to_resubmit)}, resubmitted: {resubmitted}, skipped(suspended): {skipped_suspend}")
    time.sleep(3)
    trades = xt_trader.query_stock_trades(acc) or []
    our_trades = [t for t in trades if getattr(t, "order_remark", "") == ORDER_REMARK]
    if our_trades:
        rows = [(t.stock_code, t.traded_volume, t.traded_price, t.traded_amount) for t in our_trades]
        logger.info(f"\n{pd.DataFrame(rows, columns=['stock_code', 'traded_volume', 'traded_price', 'traded_amount']).to_string(index=False)}")
    return our_trades


def run_step5_total_summary(acc, xt_trader, logger, target_positions=None, config=None):
    """打印成交成功和失败的结构化数据，返回 [(stock_code, target, actual), ...]"""
    trades = xt_trader.query_stock_trades(acc) or []
    our_trades = [t for t in trades if getattr(t, "order_remark", "") == ORDER_REMARK]
    orders = xt_trader.query_stock_orders(acc, cancelable_only=False) or []
    our_orders = [o for o in orders if getattr(o, "order_remark", "") == ORDER_REMARK or getattr(o, "strategy_name", "") == STRATEGY_NAME]

    # 成交成功
    success_rows = [
        {
            "股票": t.stock_code,
            "方向": "buy" if t.order_type == xtconstant.STOCK_BUY else "sell",
            "成交股数": t.traded_volume,
            "成交价": round(t.traded_price, 2),
            "成交金额": round(t.traded_amount, 2),
        }
        for t in our_trades
    ]

    # 失败/未完全成交：订单中非成功状态的
    fail_rows = []
    for o in our_orders:
        status = getattr(o, "order_status", 255)
        if status in (ORDER_SUCCEEDED, ORDER_PART_SUCC):
            continue
        traded = getattr(o, "traded_volume", 0) or 0
        total = getattr(o, "order_volume", 0) or 0
        remain = max(0, total - traded)
        if remain <= 0:
            continue
        otype = getattr(o, "order_type", None)
        direction = "sell" if otype == xtconstant.STOCK_SELL else "buy"
        fail_rows.append({
            "股票": o.stock_code,
            "方向": direction,
            "委托股数": total,
            "已成交": traded,
            "未成交": remain,
            "状态": status,
        })

    logger.info("--- 5) 成交结果 (结构化) ---")
    if success_rows:
        logger.info("【成交成功】")
        logger.info(f"\n{pd.DataFrame(success_rows).to_string(index=False)}")
        buy_vol = sum(r["成交股数"] for r in success_rows if r["方向"] == "buy")
        sell_vol = sum(r["成交股数"] for r in success_rows if r["方向"] == "sell")
        buy_amt = sum(r["成交金额"] for r in success_rows if r["方向"] == "buy")
        sell_amt = sum(r["成交金额"] for r in success_rows if r["方向"] == "sell")
        logger.info(f"Buy: vol={buy_vol} amt={buy_amt:.2f} | Sell: vol={sell_vol} amt={sell_amt:.2f}")
    else:
        logger.info("【成交成功】无")

    if fail_rows:
        logger.info("【成交失败/未完全成交】")
        logger.info(f"\n{pd.DataFrame(fail_rows).to_string(index=False)}")
    else:
        logger.info("【成交失败/未完全成交】无")
    
    # 计算与目标仓位的差额，并构建结构化返回
    if target_positions is not None:
        # QMT 持仓来自券商推送，有 1-6 秒延迟，交易后立即查询可能拿到旧数据
        time.sleep(5)
        # 查询当前持仓
        positions = xt_trader.query_stock_positions(acc) or []
        current_positions = {p.stock_code: p.volume for p in positions}
        # 用成交记录补全：若 API 仍显示 0 但 our_trades 有买入，说明推送未同步
        net_from_trades = {}
        for t in our_trades:
            c = t.stock_code
            vol = getattr(t, "traded_volume", 0) or 0
            if vol <= 0:
                continue
            is_buy = getattr(t, "order_type", None) == xtconstant.STOCK_BUY
            net_from_trades[c] = net_from_trades.get(c, 0) + (vol if is_buy else -vol)
        for c in target_positions:
            api_val = current_positions.get(c, 0)
            net = net_from_trades.get(c, 0)
            # API 未同步时用成交净额补全（QMT 持仓推送延迟 1-6 秒）
            if api_val == 0 and net > 0:
                current_positions[c] = net
        
        # 获取金额阈值
        min_amount = float(config.get("min_trade_amount", 0)) if config else 0
        
        # 获取股票价格
        all_codes = list(target_positions.keys())
        xtdata.subscribe_whole_quote(all_codes)
        time.sleep(0.5)
        ticks = xtdata.get_full_tick(all_codes)
        
        # 计算差额，使用与run_step2_buy_sell_list相同的逻辑和格式
        diff_rows = []
        for stock_code in sorted(target_positions.keys()):
            target = target_positions.get(stock_code, 0)
            current = current_positions.get(stock_code, 0)
            delta = target - current
            if delta == 0:
                continue
            tick = ticks.get(stock_code)
            price = _tick_last_price(tick) if tick else 0
            if price is None or price <= 0:
                continue
            amount = abs(delta) * price
            if min_amount > 0 and amount < min_amount:
                diff_rows.append({"股票": stock_code, "目标股数": "-", "账号股数": "-", "买入/卖出股数": "skip"})
                continue
            round_delta = int(np.round(delta / LOT_SIZE) * LOT_SIZE)
            if round_delta == 0:
                continue
            if round_delta < 0:
                diff_rows.append({
                    "股票": stock_code, "目标股数": target, "账号股数": current, "买入/卖出股数": -round_delta
                })
            else:
                diff_rows.append({
                    "股票": stock_code, "目标股数": target, "账号股数": current, "买入/卖出股数": round_delta
                })
        
        if diff_rows:
            logger.info("【与目标仓位的差额】")
            logger.info(f"\n{pd.DataFrame(diff_rows).to_string(index=False)}")
        else:
            logger.info("【与目标仓位的差额】无")

        # 返回结构化结果：股票代码、目标仓位、实际仓位
        result = [
            {"stock_code": c, "target": target_positions.get(c, 0), "actual": current_positions.get(c, 0)}
            for c in sorted(set(target_positions.keys()) | set(current_positions.keys()))
        ]
        return result

    return []


def _resolve_hold_path(config_dict, logger, wait_sync_sec=0):
    """
    从 sync_hold_dir 读取 hold_top.csv，取最后一天 date，复制到 hold_dir/date/hold_top.csv（若需）。
    返回 (hold_path, date_str)。
    """
    huatai_cfg = config_dict.get("huatai", {})
    sync_hold_dir = huatai_cfg.get("sync_hold_dir")
    hold_dir = huatai_cfg.get("hold_dir")

    if not sync_hold_dir or not hold_dir:
        raise ValueError("huatai 需配置 sync_hold_dir 和 hold_dir")

    if not os.path.isabs(sync_hold_dir):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        sync_hold_dir = os.path.join(project_root, sync_hold_dir)
    if not os.path.isabs(hold_dir):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        hold_dir = os.path.join(project_root, hold_dir)

    try:
        from .huatai_hold_sync import sync_hold
        path, date_str = sync_hold(sync_hold_dir, hold_dir, wait_sec=wait_sync_sec, logger=logger)
        return path, date_str
    except Exception as e:
        logger.warning(f"sync_hold failed: {e}")
        return None, None


def run(config_dict: dict, logger=None, skip_wait: bool = False):
    """
    Run Huatai trader with config dict (from service.yaml).
    config_dict must contain: huatai (path, session_id, account_id, sync_hold_dir, hold_dir),
    and optionally position_ratio, min_trade_amount.
    date 从 hold_top.csv 最后一行读取；若已过 9:25 则直接用市价下单。
    """
    if logger is None:
        log_path = config_dict.get("log_path", "./logs/huatai_trader.log")
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        logger = get_logger(log_path)

    # 解析 hold：sync_hold_dir -> 等待文件出现 -> 读 date -> 复制到 hold_dir/date/hold_top.csv
    wait_sync = config_dict.get("wait_sync_sec", -1)
    hold_top_path, _ = _resolve_hold_path(config_dict, logger, wait_sync_sec=wait_sync)
    if not hold_top_path or not os.path.exists(hold_top_path):
        raise FileNotFoundError(f"hold_top_path not found: {hold_top_path}")
    config_dict = dict(config_dict, hold_top_path=hold_top_path)

    huatai = config_dict["huatai"]
    path = os.path.abspath(huatai["path"])
    session_id = int(huatai["session_id"])
    account_id = str(huatai["account_id"]).strip()

    xt_trader = XtQuantTrader(path, session_id)
    xt_trader.start()
    conn = xt_trader.connect()
    if conn != 0:
        raise RuntimeError(f"QMT connect failed, ret={conn}")
    acc = StockAccount(account_id)
    sub = xt_trader.subscribe(acc)
    if sub != 0:
        logger.warning(f"subscribe ret {sub}")

    try:
        target_positions, total_asset = run_step1_target_positions(config_dict, acc, xt_trader, logger)
        sell_list, buy_list = run_step2_buy_sell_list(config_dict, target_positions, total_asset, acc, xt_trader, logger)

        if skip_wait:
            logger.info("(skip call auction and after-open steps)")
            return []

        # 若已过集合竞价(9:25)，跳过 step3，直接用市价下单；否则集合竞价限价单 + 开盘后市价补单
        now = datetime.now()
        if (now.hour, now.minute) >= CALL_AUCTION_END:
            logger.info("已过集合竞价时间，直接用市价下单（先卖后买）")
            run_step4_market_orders_direct(acc, xt_trader, sell_list, buy_list, logger)
        else:
            run_step3_call_auction_orders(acc, xt_trader, sell_list, buy_list, logger)
            run_step4_after_open_cancel_and_resubmit(acc, xt_trader, logger)
        result = run_step5_total_summary(acc, xt_trader, logger, target_positions, config_dict)
        return result
    finally:
        xt_trader.stop()


def main():
    parser = argparse.ArgumentParser(description="Huatai QMT: hold_top -> target -> call auction -> market resubmit")
    parser.add_argument("-c", "--config", type=str, default="yamls/service/service.yaml", help="Config path (broker=huatai)")
    parser.add_argument("-l", "--log", type=str, default="./logs/huatai_trader.log", help="Log path")
    parser.add_argument("--skip-wait", action="store_true", help="Skip waiting for auction/open (test only)")
    parser.add_argument("--wait-sync", type=int, default=-1, help="等待 hold_top.csv：-1 无限等待，0 不等待，>0 最多 N 秒")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    logger = get_logger(args.log)

    raw = load_config(args.config)
    if "huatai" in raw:
        h = raw["huatai"]
        config = {
            "position_ratio": h.get("position_ratio", 1.0),
            "min_trade_amount": h.get("min_trade_amount", 2000),
            "huatai": {
                "path": h["path"], "session_id": h["session_id"], "account_id": h["account_id"],
                "sync_hold_dir": h.get("sync_hold_dir"), "hold_dir": h.get("hold_dir"),
            },
            "log_path": args.log or "./logs/huatai_trader.log",
            "wait_sync_sec": getattr(args, "wait_sync", -1),
        }
    else:
        config = raw
    run(config, logger=logger, skip_wait=args.skip_wait)


if __name__ == "__main__":
    main()
