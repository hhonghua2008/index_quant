#!/usr/bin/env python3
"""
Hold 生成：从 pred 计算 hold_top，不依赖 qlib
- TopkStrategy: 每日 pred 取 topk，等权
- TopkLongOnlyStrategy: 每日 pred 降序取前 topk（默认可配为 3）做多，无空头；支持 index_pool / max_stocks_per_class；权重同 Topk：weight_method（equal|softmax|pred_linear|rank_linear）与可选 vol_scaling
- TopkLongShortStrategy: 前 topk 等权做多（权重和 +1）、pred 最低 tailk 等权做空（权重和 -1），多空集合不重叠；tailk 默认等于 topk
- TopkDropoutStrategy: 每天保留 topk 只，前一日持仓仅当 rank 落到 topk+n_drop 之后才剔除，再补足
- signal_smooth_n: 可选，对加权 signal 做 rolling(n).mean() 平滑
- stop_loss: 可选，止损策略（需 usim_path 提供历史价格）
- max_stocks_per_class: 可选，每个类最多选 N 只（class_type=industry|trindustry|index）
- class_type: industry(L1) | trindustry(L2) | index，默认 industry
- class_indices: class_type=index 时指定指数列表
- index_pool: 可选，指数候选池（include/exclude 模式，支持数据型 HS300/ZZ500 与规则型 CYB/KCB/BJ）
- weight_method: equal | softmax | pred_linear | rank_linear（Topk 内按 pred 赋权后再归一）
- vol_scaling: 可选，使用 usim BaseData/rollvol_{source}_w{window}.npy（无前瞻日收益滚动标准差）做 1/sigma 缩放
- absolute_filter: 可选，若 topk 预测整体低于阈值则空仓/切换 fallback_ticker（绝对收益过滤）
- style_constraint: 可选，限制同风格同时入选数量（防风格挤兑）
- SignedEtfRegressionStrategy / SignedIndexRegressionStrategy: 窄宇宙（ETF 或指数）回归 pred → 截面去均值 → 有符号权重（正做多/负对应融券目标，执行层需单独对接）
- strategy_kwargs.normalize（Signed*）: gross_one | none | equal_notional | equal_notional_half_half
  - equal_notional: 多空合计 gross=1，每个非零标的 |w| 相同（各腿名义等额）
  - equal_notional_half_half: 多头总权重 0.5 在多头间均分，空头总权重 0.5 在空头间均分（仅一侧时退化为该侧均分）
"""
import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys_path_holds = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(sys_path_holds))

from hold_utils import (
    load_pred,
    resolve_paths,
    _normalize_ticker_for_usim,
    _normalize_ticker_for_industry_match,
)


# 规则型指数：按股票代码判断，无需 usim 数据
_CODE_BASED_INDICES = {'CYB', 'KCB', 'BJ', 'SSE', 'SZE'}


def _parse_index_pool_config(config):
    """解析 index_pool 配置，返回 (mode, indices) 或 None"""
    cfg = config.get('index_pool')
    if not cfg:
        return None
    if isinstance(cfg, (list, tuple)):
        return ('include', list(cfg))
    mode = cfg.get('mode', 'include')
    indices = cfg.get('indices', cfg.get('index', []))
    if isinstance(indices, str):
        indices = [indices]
    if not indices:
        return None
    return (mode, indices)


def _is_ticker_in_code_pool(ticker, index_name):
    """ticker 是否属于指定规则型指数（与 pearson get_cyb/get_kcb/get_bj 一致）"""
    t = str(ticker).upper()
    code = t.split('.')[0] if '.' in t else t
    code = code.replace('SSE', '').replace('SZE', '').replace('SH', '').replace('SZ', '').replace('BJ', '')
    if index_name == 'CYB':
        return code.startswith('30')
    if index_name == 'KCB':
        return code.startswith('68')
    if index_name == 'BJ':
        return t.endswith('.BJ') or '.BJ' in t
    if index_name == 'SSE':
        return t.endswith('.SSE') or t.endswith('.SH') or '.SSE' in t or '.SH' in t
    if index_name == 'SZE':
        return t.endswith('.SZE') or t.endswith('.SZ') or '.SZE' in t or '.SZ' in t
    return False


def _load_index_pool_mask(usim_path, pred_df, mode, indices):
    """
    加载指数候选池 mask。
    返回: (date_to_valid_tickers: dict[int, set], mode)
    date_to_valid_tickers[date] = 当日可交易股票集合（include 时为在池内，exclude 时为不在池内）
    """
    dates = sorted(pred_df.index)
    all_cols = set(pred_df.columns)
    date_to_in_pool = {}  # date -> set of tickers in any of the indices

    code_based = [i for i in indices if i in _CODE_BASED_INDICES]
    data_based = [i for i in indices if i not in _CODE_BASED_INDICES]

    # 规则型：一次性计算
    code_pool = set()
    if code_based:
        for c in all_cols:
            if any(_is_ticker_in_code_pool(c, idx) for idx in code_based):
                code_pool.add(c)

    # 数据型：从 usim 加载
    if data_based and usim_path and Path(usim_path).exists():
        from pearson.meta.meta import BasicUniv
        start_date = int(pred_df.index.min())
        end_date = int(pred_df.index.max())
        try:
            univ = BasicUniv(upath=usim_path, start_date=start_date, end_date=end_date)
        except Exception:
            univ = None
        if univ is not None:
            usim_tickers = list(univ.tickers)
            ticker_to_j = {_normalize_ticker_for_usim(t): j for j, t in enumerate(usim_tickers)}
            for idx_name in data_based:
                try:
                    w = univ.load(f'{idx_name}/weight.npy')
                except Exception:
                    continue
                # w: (n_days, n_insts)
                usim_dates = univ.dates
                date_to_i = {int(d): i for i, d in enumerate(usim_dates)}
                for date in dates:
                    i = date_to_i.get(int(date))
                    if i is None:
                        continue
                    row = w[i, :] if w.ndim == 2 else w[i]
                    for ticker in all_cols:
                        norm = _normalize_ticker_for_usim(ticker)
                        j = ticker_to_j.get(norm) or ticker_to_j.get(ticker)
                        if j is not None and j < len(row):
                            val = row[j]
                            if np.isfinite(val) and val > 0:
                                date_to_in_pool.setdefault(date, set()).add(ticker)
    else:
        for date in dates:
            date_to_in_pool[date] = set()

    # 合并：每个 date 的 in_pool = code_pool | data_pool[date]
    for date in dates:
        in_any = date_to_in_pool.get(date, set()) | code_pool
        if mode == 'include':
            date_to_in_pool[date] = in_any
        else:
            date_to_in_pool[date] = all_cols - in_any

    return date_to_in_pool, mode


def _tie_breaker_scores(scores):
    """分数相同时优先主板(SH/SZ)而非北交所(BJ)"""
    def _priority(ticker):
        t = str(ticker).upper()
        if '.SH' in t or 'SH' in t:
            return 2
        if '.SZ' in t or 'SZ' in t:
            return 1
        return 0
    eps = 1e-12 * np.array([_priority(s) for s in scores.index])
    return pd.Series(scores.values.astype(float) + eps, index=scores.index)


def _load_industry_mapping(usim_path, pred_df, industry_type='industry'):
    """
    从 usim_path 通过 pearson BasicUniv 加载行业信息。
    industry_type: 'industry' (L1 一级行业) | 'trindustry' (L2 二级行业)
    返回: dict, key 为 pred 中可能出现的 ticker 格式，value 为行业索引（用于分组约束）
    """
    if not usim_path or not Path(usim_path).exists():
        return {}
    from pearson.meta.meta import BasicUniv
    start_date = int(pred_df.index.min())
    end_date = int(pred_df.index.max())
    try:
        univ = BasicUniv(upath=usim_path, start_date=start_date, end_date=end_date)
    except Exception:
        return {}
    usim_tickers = list(univ.tickers)
    try:
        ind_arr = univ.get_industry(industry_type)
    except Exception:
        return {}
    # ind_arr: (n_days, n_insts), 行业索引 per (date, ticker)
    n_days, n_insts = ind_arr.shape
    ticker_to_industry = {}
    for j, ticker in enumerate(usim_tickers):
        if j >= n_insts:
            break
        vals = np.asarray(ind_arr[:, j], dtype=float)
        valid = vals[~(np.isnan(vals) | (vals < 0))]
        ind = int(valid[-1]) if len(valid) > 0 else -1
        if ind < 0:
            continue
        # 存多种 ticker 格式便于 pred 中的列名匹配
        ticker_to_industry[str(ticker)] = ind
        norm_usim = _normalize_ticker_for_usim(ticker)
        if norm_usim:
            ticker_to_industry[norm_usim] = ind
        norm_ind = _normalize_ticker_for_industry_match(ticker)
        if norm_ind:
            ticker_to_industry[norm_ind] = ind
        t_upper = str(ticker).upper()
        if '.SSE' in t_upper or t_upper.endswith('.SH'):
            code = t_upper.split('.')[0].replace('SSE', '').replace('SH', '')
            if code:
                ticker_to_industry['SH' + code] = ind
        elif '.SZE' in t_upper or t_upper.endswith('.SZ'):
            code = t_upper.split('.')[0].replace('SZE', '').replace('SZ', '')
            if code:
                ticker_to_industry['SZ' + code] = ind
    return ticker_to_industry


def _load_index_class_mapping(usim_path, pred_df, indices):
    """
    加载指数类映射，用于 class_type=index 的类约束。
    返回: date_to_ticker_to_indices: dict[date, dict[ticker, set of index names]]
    股票可属于多个指数，每个指数作为独立类。
    """
    if not usim_path or not Path(usim_path).exists() or not indices:
        return {}
    data_based = [i for i in indices if i not in _CODE_BASED_INDICES]
    if not data_based:
        return {}

    from pearson.meta.meta import BasicUniv
    start_date = int(pred_df.index.min())
    end_date = int(pred_df.index.max())
    try:
        univ = BasicUniv(upath=usim_path, start_date=start_date, end_date=end_date)
    except Exception:
        return {}
    usim_tickers = list(univ.tickers)
    ticker_to_j = {_normalize_ticker_for_usim(t): j for j, t in enumerate(usim_tickers)}
    all_cols = set(pred_df.columns)
    dates = sorted(pred_df.index)
    date_to_ticker_to_indices = {}

    for idx_name in data_based:
        try:
            w = univ.load(f'{idx_name}/weight.npy')
        except Exception:
            continue
        usim_dates = univ.dates
        date_to_i = {int(d): i for i, d in enumerate(usim_dates)}
        for date in dates:
            i = date_to_i.get(int(date))
            if i is None:
                continue
            row = w[i, :] if w.ndim == 2 else w[i]
            for ticker in all_cols:
                norm = _normalize_ticker_for_usim(ticker)
                j = ticker_to_j.get(norm) or ticker_to_j.get(ticker)
                if j is not None and j < len(row):
                    val = row[j]
                    if np.isfinite(val) and val > 0:
                        date_to_ticker_to_indices.setdefault(date, {}).setdefault(ticker, set()).add(idx_name)

    # 规则型指数：所有日期相同
    code_based = [i for i in indices if i in _CODE_BASED_INDICES]
    if code_based:
        for date in dates:
            for c in all_cols:
                if any(_is_ticker_in_code_pool(c, idx) for idx in code_based):
                    date_to_ticker_to_indices.setdefault(date, {}).setdefault(c, set()).update(code_based)

    return date_to_ticker_to_indices


def _apply_class_constraint(ranked_list, ticker_to_classes, max_per_class, date=None, date_to_ticker_to_indices=None):
    """
    类约束：从 ranked_list 按顺序选取，每个类最多选 max_per_class 只。
    ticker_to_classes: ticker -> 单个 class_id（industry/trindustry）或 None 表示用 date_to_ticker_to_indices
    date_to_ticker_to_indices: 当 class_type=index 时，date -> dict(ticker -> set of index names)
    无类信息的股票归入 __unknown__，同样受限制。
    """
    if max_per_class is None or max_per_class <= 0:
        return ranked_list
    if date_to_ticker_to_indices is not None and date is not None:
        ticker_to_classes = date_to_ticker_to_indices.get(date, {})
        if not ticker_to_classes:
            return ranked_list
    elif not ticker_to_classes:
        return ranked_list

    class_count = {}
    result = []
    for s in ranked_list:
        classes = ticker_to_classes.get(s)
        if classes is None:
            classes = ticker_to_classes.get(_normalize_ticker_for_industry_match(s))
        if classes is None:
            classes = ('__unknown__',) if date_to_ticker_to_indices is None else ()
        elif not isinstance(classes, (list, tuple, set, frozenset)):
            classes = (classes,)
        if all(class_count.get(c, 0) < max_per_class for c in classes):
            result.append(s)
            for c in classes:
                class_count[c] = class_count.get(c, 0) + 1
    return result


def _build_style_map(style_cfg):
    """style_constraint.groups -> ticker:style"""
    if not isinstance(style_cfg, dict):
        return {}
    groups = style_cfg.get('groups') or {}
    ticker_to_style = {}
    for style, tickers in groups.items():
        if isinstance(tickers, str):
            tickers = [tickers]
        for t in (tickers or []):
            k = str(t).strip()
            if k:
                ticker_to_style[k] = str(style)
    return ticker_to_style


def _apply_style_constraint(ranked_list, ticker_to_style, max_per_style):
    """按排名顺序选取，每个 style 最多 max_per_style 个。"""
    if not ticker_to_style or max_per_style is None or int(max_per_style) <= 0:
        return ranked_list
    max_per_style = int(max_per_style)
    out = []
    cnt = {}
    for t in ranked_list:
        sty = ticker_to_style.get(t)
        if sty is None:
            out.append(t)
            continue
        if cnt.get(sty, 0) >= max_per_style:
            continue
        out.append(t)
        cnt[sty] = cnt.get(sty, 0) + 1
    return out


def _maybe_apply_absolute_filter(ranked, topk, abs_cfg, all_cols):
    """
    绝对收益过滤：
    - mode=all_topk_below_threshold（默认）：topk 内全部 <= min_score 时触发
    - mode=top1_below_threshold：top1 <= min_score 时触发
    触发后：
    - action=cash（默认）：空仓
    - action=fallback：仅持有 fallback_ticker（若存在于列）
    返回 (triggered: bool, hold_list_override: list | None)
    """
    if not isinstance(abs_cfg, dict) or not abs_cfg.get('enabled'):
        return False, None
    if ranked is None or len(ranked) == 0:
        return True, []
    k = min(int(topk), len(ranked))
    if k <= 0:
        return True, []
    min_score = float(abs_cfg.get('min_score', 0.0))
    mode = str(abs_cfg.get('mode', 'all_topk_below_threshold')).lower()
    vals = ranked.values[:k].astype(float)
    if mode == 'top1_below_threshold':
        trigger = bool(vals[0] <= min_score)
    else:
        trigger = bool(np.all(vals <= min_score))
    if not trigger:
        return False, None
    action = str(abs_cfg.get('action', 'cash')).lower()
    if action == 'fallback':
        fb = str(abs_cfg.get('fallback_ticker', '')).strip()
        if fb in all_cols:
            return True, [fb]
    return True, []


def _load_price_data(usim_path, pred_df, cost_price_type='open'):
    """
    从 usim 加载价格数据，返回与 pred_df 对齐的 DataFrame。
    cost_price_type: 'open' | 'vwap'
    """
    from pearson.meta.meta import BasicUniv
    start_date = int(pred_df.index.min())
    end_date = int(pred_df.index.max())
    univ = BasicUniv(upath=usim_path, start_date=start_date, end_date=end_date)
    usim_dates = univ.dates
    usim_tickers = list(univ.tickers)
    # normalized ticker -> usim column index
    ticker_to_j = {_normalize_ticker_for_usim(t): j for j, t in enumerate(usim_tickers)}
    # load open
    open_arr = univ.load('BaseData/open.npy')
    if cost_price_type == 'open':
        price_arr = open_arr
    else:
        # vwap = amount * 10 / vol
        amount = univ.load('BaseData/amount.npy')
        vol = univ.load('BaseData/vol.npy')
        vwap = np.zeros_like(amount)
        mask = vol > 0
        vwap[mask] = amount[mask] * 10.0 / vol[mask]
        vwap[~mask] = np.nan
        price_arr = vwap
    # build DataFrame index=dates, columns=pred_df.columns
    date_to_i = {int(d): i for i, d in enumerate(usim_dates)}
    rows = []
    for date in pred_df.index:
        date_int = int(date)
        i = date_to_i.get(date_int)
        if i is None:
            rows.append({c: np.nan for c in pred_df.columns})
            continue
        row = {}
        for ticker in pred_df.columns:
            norm = _normalize_ticker_for_usim(ticker)
            j = ticker_to_j.get(norm) or ticker_to_j.get(ticker)
            if j is not None:
                val = price_arr[i, j]
                row[ticker] = float(val) if np.isfinite(val) else np.nan
            else:
                row[ticker] = np.nan
        rows.append(row)
    return pd.DataFrame(rows, index=pred_df.index, columns=pred_df.columns)


def _load_roll_vol_df(usim_path, pred_df, window, source='close'):
    """
    加载 usim 预计算的滚动波动率，对齐 pred_df 的 index/columns。
    优先 rollvol_{source}_w{window}.npy；缺失时尝试 close_volatility.npy / vwap_volatility.npy 并告警。
    """
    usim_path = Path(usim_path)
    base = usim_path / 'BaseData'
    fname = f'rollvol_{source}_w{window}.npy'
    fpath = base / fname
    if not fpath.exists():
        legacy = 'close_volatility.npy' if source == 'close' else 'vwap_volatility.npy'
        leg = base / legacy
        if leg.exists():
            import warnings
            warnings.warn(
                f'未找到 {fname}，暂用 {legacy}；请重跑 usim 以生成无前瞻的 rollvol 文件'
            )
            fpath = leg
        else:
            raise FileNotFoundError(
                f'波动率文件不存在: {base / fname}（且无 {legacy}），请配置 volatility.windows 并重跑 usim'
            )
    vol_arr = np.load(fpath, allow_pickle=True)
    from pearson.meta.meta import BasicUniv
    start_date = int(pred_df.index.min())
    end_date = int(pred_df.index.max())
    univ = BasicUniv(upath=str(usim_path), start_date=start_date, end_date=end_date)
    usim_dates = univ.dates
    usim_tickers = list(univ.tickers)
    ticker_to_j = {_normalize_ticker_for_usim(t): j for j, t in enumerate(usim_tickers)}
    date_to_i = {int(d): i for i, d in enumerate(usim_dates)}
    rows = []
    for date in pred_df.index:
        date_int = int(date)
        i = date_to_i.get(date_int)
        if i is None or i >= vol_arr.shape[0]:
            rows.append({c: np.nan for c in pred_df.columns})
            continue
        row = {}
        for ticker in pred_df.columns:
            norm = _normalize_ticker_for_usim(ticker)
            j = ticker_to_j.get(norm) or ticker_to_j.get(ticker)
            if j is not None and j < vol_arr.shape[1]:
                val = vol_arr[i, j]
                row[ticker] = float(val) if np.isfinite(val) else np.nan
            else:
                row[ticker] = np.nan
        rows.append(row)
    return pd.DataFrame(rows, index=pred_df.index, columns=pred_df.columns)


def _hold_list_in_rank_order(hold, ranked_list):
    """hold 内股票按当日排名顺序排列（高 pred 在前）；无 pred 的持仓排在末尾"""
    ordered = [s for s in ranked_list if s in hold]
    tail = sorted(s for s in hold if s not in ordered)
    return ordered + tail


def _base_weights_for_hold(hold_list, pred_row, weight_method, wm_kwargs):
    """hold_list 非空；返回 ticker -> 权重，和为 1"""
    wm_kwargs = wm_kwargs or {}
    n = len(hold_list)
    if n == 0:
        return {}
    method = (weight_method or 'equal').lower()
    if method == 'equal':
        w = 1.0 / n
        return {s: w for s in hold_list}
    scores = pd.Series({s: float(pred_row.get(s, np.nan)) for s in hold_list}, dtype=float)
    scores = scores.fillna(0.0)
    if method == 'softmax':
        t = float(wm_kwargs.get('temperature', 1.0))
        if t <= 0:
            t = 1e-6
        x = scores.values.astype(np.float64)
        x = x - np.nanmax(x)
        ex = np.exp(x / t)
        ssum = ex.sum()
        if ssum <= 0 or not np.isfinite(ssum):
            w = 1.0 / n
            return {s: w for s in hold_list}
        ex = ex / ssum
        return {s: float(ex[i]) for i, s in enumerate(hold_list)}
    if method == 'pred_linear':
        eps = float(wm_kwargs.get('epsilon', 1e-12))
        shifted = scores - scores.min() + eps
        tot = shifted.sum()
        if tot <= 0 or not np.isfinite(float(tot)):
            w = 1.0 / n
            return {s: w for s in hold_list}
        return {s: float(shifted[s] / tot) for s in hold_list}
    if method == 'rank_linear':
        weights = {s: float(n - i) for i, s in enumerate(hold_list)}
        tot = sum(weights.values())
        return {s: weights[s] / tot for s in hold_list}
    w = 1.0 / n
    return {s: w for s in hold_list}


def _apply_inv_vol_weights(weights, vol_row, floor):
    """w_i <- w_i / sigma_i，再归一；sigma 缺失或过小用 floor"""
    floor = float(floor)
    if not weights:
        return weights
    out = {}
    for t, w in weights.items():
        sig = vol_row[t] if t in vol_row.index else np.nan
        if not np.isfinite(sig) or sig < floor:
            sig = floor
        out[t] = w * sig
    ssum = sum(out.values())
    if ssum <= 0 or not np.isfinite(ssum):
        return weights
    return {t: out[t] / ssum for t in out}


def _compose_hold_weights(hold_list, pred_row, weight_method, wm_kwargs, vol_df, date, use_vol, vol_floor):
    w = _base_weights_for_hold(hold_list, pred_row, weight_method, wm_kwargs)
    if use_vol and vol_df is not None and date in vol_df.index and w:
        w = _apply_inv_vol_weights(w, vol_df.loc[date], vol_floor)
    row = {}
    for t, wt in w.items():
        row[t] = wt
    return row


def _row_from_weights(all_cols, weights_dict):
    return {c: float(weights_dict.get(c, 0.0)) for c in all_cols}


def _get_stop_loss_removals(hold, cost, hold_days, price_df, current_date, stop_loss_cfg):
    """返回因止损需剔除的股票集合"""
    if not stop_loss_cfg or not stop_loss_cfg.get('enabled') or price_df is None:
        return set()
    pct_threshold = stop_loss_cfg.get('pct_threshold', -0.05)
    min_hold_days = stop_loss_cfg.get('min_hold_days', 0)
    time_stop_days = stop_loss_cfg.get('time_stop_days', 0) or 99999
    to_remove = set()
    for s in hold:
        if s not in price_df.columns or current_date not in price_df.index:
            continue
        px = price_df.loc[current_date, s]
        if np.isnan(px) or px <= 0 or s not in cost or cost[s] <= 0:
            continue
        days = hold_days.get(s, 0)
        pnl_pct = (px - cost[s]) / cost[s]
        if min_hold_days <= days and pnl_pct < pct_threshold:
            to_remove.add(s)
        elif time_stop_days > 0 and days >= time_stop_days and pnl_pct < 0:
            to_remove.add(s)
    return to_remove


def _refill_hold(hold, ranked_list, topk, stop_loss_dates, current_date, price_df, cooldown_days):
    """从 ranked_list 补足到 topk，跳过 cooldown 内的股票"""
    if cooldown_days <= 0 or price_df is None:
        for s in ranked_list:
            if len(hold) >= topk:
                break
            if s not in hold:
                hold.add(s)
        return hold
    dates_sorted = sorted(price_df.index)
    date_to_idx = {int(d): i for i, d in enumerate(dates_sorted)}
    idx = date_to_idx.get(int(current_date), len(dates_sorted) - 1)
    for s in ranked_list:
        if len(hold) >= topk:
            break
        if s in hold:
            continue
        last_stop = stop_loss_dates.get(s)
        if last_stop is not None:
            stop_idx = date_to_idx.get(last_stop, -1)
            if stop_idx >= 0 and idx - stop_idx < cooldown_days:
                continue
        hold.add(s)
    return hold


def _topk_strategy(
    pred_df, topk, weight_method='equal', price_df=None, stop_loss_cfg=None,
    ticker_to_class=None, date_to_ticker_to_indices=None, max_per_class=None,
    index_pool_mask=None,
    weight_method_kwargs=None,
    vol_df=None,
    use_vol_scaling=False,
    vol_floor=1e-6,
    absolute_filter=None,
    style_ticker_to_style=None,
    style_max_per_style=None,
    style_monitor=None,
):
    """
    TopkStrategy: 每日 pred 取 topk；权重由 weight_method 与可选 vol_scaling 决定。
    返回: DataFrame index=日期, columns=股票, values=权重
    """
    dates = sorted(pred_df.index)
    all_cols = pred_df.columns.tolist()
    cost, hold_days, stop_loss_dates = {}, {}, {}
    hold = None
    use_stop = stop_loss_cfg and stop_loss_cfg.get('enabled') and price_df is not None
    cooldown = (stop_loss_cfg or {}).get('cooldown_days', 0) or 0
    wm_kwargs = weight_method_kwargs or {}

    rows = []
    for date in dates:
        row = pred_df.loc[date].dropna()
        if index_pool_mask:
            valid_tickers = index_pool_mask.get(date, set())
            if valid_tickers:
                row = row[[c for c in row.index if c in valid_tickers]]
        if len(row) == 0:
            if hold:
                hold_list = sorted(hold)
                pred_row = pred_df.loc[date] if date in pred_df.index else pd.Series(dtype=float)
                weights = _compose_hold_weights(
                    hold_list, pred_row, 'equal', {}, vol_df, date, use_vol_scaling, vol_floor,
                )
                rows.append(_row_from_weights(all_cols, weights))
            else:
                rows.append({c: 0.0 for c in all_cols})
            continue
        ranked = _tie_breaker_scores(row).sort_values(ascending=False)
        ranked_list = ranked.index.tolist()
        ranked_list = _apply_class_constraint(
            ranked_list,
            ticker_to_classes=ticker_to_class or {},
            max_per_class=max_per_class,
            date=date,
            date_to_ticker_to_indices=date_to_ticker_to_indices,
        )
        ranked_list = _apply_style_constraint(ranked_list, style_ticker_to_style, style_max_per_style)
        if style_monitor is not None:
            style_monitor['days'] = style_monitor.get('days', 0) + 1
            if style_ticker_to_style and style_max_per_style and int(style_max_per_style) > 0:
                k_chk = min(int(topk), len(ranked.index))
                pre = ranked.index.tolist()[:k_chk]
                cnt = {}
                for t in pre:
                    sty = style_ticker_to_style.get(t)
                    if sty:
                        cnt[sty] = cnt.get(sty, 0) + 1
                if any(v > int(style_max_per_style) for v in cnt.values()):
                    style_monitor['pre_breach_days'] = style_monitor.get('pre_breach_days', 0) + 1
        trig, forced_hold = _maybe_apply_absolute_filter(ranked, topk, absolute_filter, all_cols)
        if trig:
            raw_top = forced_hold
        else:
            raw_top = ranked_list[:min(topk, len(ranked_list))]

        if hold is None:
            hold = set(raw_top)
            for s in hold:
                if price_df is not None and date in price_df.index and s in price_df.columns:
                    p = price_df.loc[date, s]
                    cost[s] = float(p) if np.isfinite(p) and p > 0 else 1.0
                else:
                    cost[s] = 1.0
                hold_days[s] = 1
        else:
            if index_pool_mask:
                valid_tickers = index_pool_mask.get(date, set())
                hold = hold & valid_tickers
            if use_stop:
                to_remove = _get_stop_loss_removals(hold, cost, hold_days, price_df, date, stop_loss_cfg)
                for s in to_remove:
                    hold.discard(s)
                    stop_loss_dates[s] = int(date)
                hold = _refill_hold(hold, ranked_list, topk, stop_loss_dates, date, price_df, cooldown)
            else:
                hold = set(raw_top)
                for s in hold:
                    if s not in cost and price_df is not None and date in price_df.index and s in price_df.columns:
                        p = price_df.loc[date, s]
                        cost[s] = float(p) if np.isfinite(p) and p > 0 else 1.0
                    elif s not in cost:
                        cost[s] = 1.0
                    hold_days[s] = hold_days.get(s, 0) + 1

            for s in hold:
                if s not in cost and price_df is not None and date in price_df.index and s in price_df.columns:
                    p = price_df.loc[date, s]
                    cost[s] = float(p) if np.isfinite(p) and p > 0 else 1.0
                elif s not in cost:
                    cost[s] = 1.0
                hold_days[s] = hold_days.get(s, 0) + 1

        hold_list = _hold_list_in_rank_order(hold, ranked_list)
        pred_row = pred_df.loc[date]
        weights = _compose_hold_weights(
            hold_list, pred_row, weight_method, wm_kwargs, vol_df, date, use_vol_scaling, vol_floor,
        )
        rows.append(_row_from_weights(all_cols, weights))
    return pd.DataFrame(rows, index=dates, columns=all_cols)


def _topk_long_only_strategy(
    pred_df,
    topk,
    ticker_to_class=None,
    date_to_ticker_to_indices=None,
    max_per_class=None,
    index_pool_mask=None,
    weight_method='equal',
    weight_method_kwargs=None,
    vol_df=None,
    use_vol_scaling=False,
    vol_floor=1e-6,
    absolute_filter=None,
    style_ticker_to_style=None,
    style_max_per_style=None,
    style_monitor=None,
):
    """
    TopkLongOnlyStrategy: 每日截面 pred 降序取前 topk 只，做多（权重和为 1），其余为 0。
    topk 内权重由 weight_method / weight_method_kwargs 与可选 vol_scaling 决定（与 TopkStrategy 一致）。
    无空头、无 dropout；每日独立选股（不保留昨日持仓逻辑）。止损等未接入。
    """
    wm_kwargs = weight_method_kwargs or {}
    dates = sorted(pred_df.index)
    all_cols = pred_df.columns.tolist()
    rows = []
    for date in dates:
        row = pred_df.loc[date].dropna()
        if index_pool_mask:
            valid_tickers = index_pool_mask.get(date, set())
            if valid_tickers:
                row = row[[c for c in row.index if c in valid_tickers]]
        if len(row) == 0:
            rows.append({c: 0.0 for c in all_cols})
            continue
        ranked = _tie_breaker_scores(row).sort_values(ascending=False)
        ranked_list = ranked.index.tolist()
        ranked_list = _apply_class_constraint(
            ranked_list,
            ticker_to_classes=ticker_to_class or {},
            max_per_class=max_per_class,
            date=date,
            date_to_ticker_to_indices=date_to_ticker_to_indices,
        )
        ranked_list = _apply_style_constraint(ranked_list, style_ticker_to_style, style_max_per_style)
        if style_monitor is not None:
            style_monitor['days'] = style_monitor.get('days', 0) + 1
            if style_ticker_to_style and style_max_per_style and int(style_max_per_style) > 0:
                k_chk = min(int(topk), len(ranked.index))
                pre = ranked.index.tolist()[:k_chk]
                cnt = {}
                for t in pre:
                    sty = style_ticker_to_style.get(t)
                    if sty:
                        cnt[sty] = cnt.get(sty, 0) + 1
                if any(v > int(style_max_per_style) for v in cnt.values()):
                    style_monitor['pre_breach_days'] = style_monitor.get('pre_breach_days', 0) + 1
        trig, forced_hold = _maybe_apply_absolute_filter(ranked, topk, absolute_filter, all_cols)
        if trig:
            hold_list = forced_hold
            k = len(hold_list)
        else:
            k = min(int(topk), len(ranked_list))
            hold_list = ranked_list[:k]
        if k <= 0:
            rows.append({c: 0.0 for c in all_cols})
            continue
        pred_row = pred_df.loc[date]
        weights = _compose_hold_weights(
            hold_list,
            pred_row,
            weight_method,
            wm_kwargs,
            vol_df,
            date,
            use_vol_scaling,
            vol_floor,
        )
        rows.append(_row_from_weights(all_cols, weights))
    return pd.DataFrame(rows, index=dates, columns=all_cols)


def _topk_long_short_strategy(
    pred_df,
    topk,
    tailk,
    ticker_to_class=None,
    date_to_ticker_to_indices=None,
    max_per_class=None,
    index_pool_mask=None,
):
    """
    TopkLongShortStrategy: 每日截面 pred 降序；前 topk 只等权做多（各 +1/topk，多头合计 +1），
    在其余标的中从 pred 最低端取 tailk 只等权做空（各 -1/tailk，空头合计 -1），多空无重叠。
    支持 index_pool / max_stocks_per_class（与 TopkLongOnly 相同，先对 ranked 做类约束再取长/短名单）。
    """
    dates = sorted(pred_df.index)
    all_cols = pred_df.columns.tolist()
    rows = []
    tk = max(0, int(topk))
    nk = max(0, int(tailk))
    for date in dates:
        row = pred_df.loc[date].dropna()
        if index_pool_mask:
            valid_tickers = index_pool_mask.get(date, set())
            if valid_tickers:
                row = row[[c for c in row.index if c in valid_tickers]]
        if len(row) == 0:
            rows.append({c: 0.0 for c in all_cols})
            continue
        ranked = _tie_breaker_scores(row).sort_values(ascending=False)
        ranked_list = ranked.index.tolist()
        ranked_list = _apply_class_constraint(
            ranked_list,
            ticker_to_classes=ticker_to_class or {},
            max_per_class=max_per_class,
            date=date,
            date_to_ticker_to_indices=date_to_ticker_to_indices,
        )
        n = len(ranked_list)
        if n == 0:
            rows.append({c: 0.0 for c in all_cols})
            continue
        k_long = min(tk, n)
        long_list = ranked_list[:k_long]
        long_set = set(long_list)
        short_list = []
        if nk > 0:
            for s in reversed(ranked_list):
                if s in long_set:
                    continue
                short_list.append(s)
                if len(short_list) >= nk:
                    break
        weights = {}
        if long_list:
            wl = 1.0 / len(long_list)
            for s in long_list:
                weights[s] = wl
        if short_list:
            ws = -1.0 / len(short_list)
            for s in short_list:
                weights[s] = ws
        rows.append(_row_from_weights(all_cols, weights))
    return pd.DataFrame(rows, index=dates, columns=all_cols)


def _topk_dropout_strategy(
    pred_df, topk, n_drop, price_df=None, stop_loss_cfg=None,
    ticker_to_class=None, date_to_ticker_to_indices=None, max_per_class=None,
    index_pool_mask=None,
    weight_method='equal',
    weight_method_kwargs=None,
    vol_df=None,
    use_vol_scaling=False,
    vol_floor=1e-6,
    absolute_filter=None,
    style_ticker_to_style=None,
    style_max_per_style=None,
    style_monitor=None,
):
    """
    TopkDropoutStrategy: 每天保留 topk 只股票
    - 首日: pred 取 topk
    - 后续: 前一天的 topk 股票，仅当当天 rank 落到 topk + n_drop 之后才剔除（rank > topk + n_drop），
      然后从当天 rank 靠前的股票中补足到 topk
    - 若启用止损：先对 rank 剔除后的持仓做止损检查，再补足
    """
    dates = sorted(pred_df.index)
    all_cols = pred_df.columns.tolist()
    hold = None
    cost, hold_days, stop_loss_dates = {}, {}, {}
    use_stop = stop_loss_cfg and stop_loss_cfg.get('enabled') and price_df is not None
    cooldown = (stop_loss_cfg or {}).get('cooldown_days', 0) or 0
    rank_threshold = topk + n_drop  # 超过此排名才剔除
    rows = []
    wm_kwargs = weight_method_kwargs or {}

    for date in dates:
        row = pred_df.loc[date].dropna()
        if index_pool_mask:
            valid_tickers = index_pool_mask.get(date, set())
            if valid_tickers:
                row = row[[c for c in row.index if c in valid_tickers]]
        if len(row) == 0:
            if hold:
                hold_list = sorted(hold)
                pred_row = pred_df.loc[date] if date in pred_df.index else pd.Series(dtype=float)
                weights = _compose_hold_weights(
                    hold_list, pred_row, 'equal', {}, vol_df, date, use_vol_scaling, vol_floor,
                )
                rows.append(_row_from_weights(all_cols, weights))
            else:
                rows.append({c: 0.0 for c in all_cols})
            continue
        ranked = _tie_breaker_scores(row).sort_values(ascending=False)
        ranked_list = ranked.index.tolist()
        ranked_list = _apply_class_constraint(
            ranked_list,
            ticker_to_classes=ticker_to_class or {},
            max_per_class=max_per_class,
            date=date,
            date_to_ticker_to_indices=date_to_ticker_to_indices,
        )
        ranked_list = _apply_style_constraint(ranked_list, style_ticker_to_style, style_max_per_style)
        if style_monitor is not None:
            style_monitor['days'] = style_monitor.get('days', 0) + 1
            if style_ticker_to_style and style_max_per_style and int(style_max_per_style) > 0:
                k_chk = min(int(topk), len(ranked.index))
                pre = ranked.index.tolist()[:k_chk]
                cnt = {}
                for t in pre:
                    sty = style_ticker_to_style.get(t)
                    if sty:
                        cnt[sty] = cnt.get(sty, 0) + 1
                if any(v > int(style_max_per_style) for v in cnt.values()):
                    style_monitor['pre_breach_days'] = style_monitor.get('pre_breach_days', 0) + 1
        trig, forced_hold = _maybe_apply_absolute_filter(ranked, topk, absolute_filter, all_cols)
        if hold is None:
            if trig:
                hold = set(forced_hold)
            else:
                hold = set(ranked_list[:min(topk, len(ranked_list))])
            for s in hold:
                if price_df is not None and date in price_df.index and s in price_df.columns:
                    p = price_df.loc[date, s]
                    cost[s] = float(p) if np.isfinite(p) and p > 0 else 1.0
                else:
                    cost[s] = 1.0
                hold_days[s] = 1
        else:
            if trig:
                hold = set(forced_hold)
                hold_list = _hold_list_in_rank_order(hold, ranked_list)
                pred_row = pred_df.loc[date]
                weights = _compose_hold_weights(
                    hold_list, pred_row, weight_method, wm_kwargs, vol_df, date, use_vol_scaling, vol_floor,
                )
                rows.append(_row_from_weights(all_cols, weights))
                continue
            if index_pool_mask:
                valid_tickers = index_pool_mask.get(date, set())
                hold = hold & valid_tickers
            # 剔除：前一天 hold 中，当天 rank > topk + n_drop 的股票
            to_drop = set()
            for s in hold:
                if s in ranked.index:
                    rank_1based = ranked.index.get_loc(s) + 1  # 1-based rank
                    if rank_1based > rank_threshold:
                        to_drop.add(s)
                else:
                    to_drop.add(s)  # 不在当天 pred 中，剔除
            hold = hold - to_drop
            # 止损：对剩余持仓检查
            if use_stop:
                to_remove = _get_stop_loss_removals(hold, cost, hold_days, price_df, date, stop_loss_cfg)
                for s in to_remove:
                    hold.discard(s)
                    stop_loss_dates[s] = int(date)
            # 补足到 topk
            hold = _refill_hold(hold, ranked_list, topk, stop_loss_dates, date, price_df, cooldown)
            for s in hold:
                if s not in cost and price_df is not None and date in price_df.index and s in price_df.columns:
                    p = price_df.loc[date, s]
                    cost[s] = float(p) if np.isfinite(p) and p > 0 else 1.0
                elif s not in cost:
                    cost[s] = 1.0
                hold_days[s] = hold_days.get(s, 0) + 1
        hold_list = _hold_list_in_rank_order(hold, ranked_list)
        pred_row = pred_df.loc[date]
        weights = _compose_hold_weights(
            hold_list, pred_row, weight_method, wm_kwargs, vol_df, date, use_vol_scaling, vol_floor,
        )
        rows.append(_row_from_weights(all_cols, weights))
    return pd.DataFrame(rows, index=dates, columns=all_cols)


def _signed_equal_notional_weights(w: pd.Series, mode: str) -> dict:
    """
    w: demean 后的截面打分，仅用符号分多空；返回 ticker -> 权重（全列 0 补齐由调用方处理）。
    mode: equal_notional | equal_notional_half_half
    """
    pos = [str(t) for t in w.index if float(w[t]) > 0]
    neg = [str(t) for t in w.index if float(w[t]) < 0]
    out: dict = {}
    if mode == 'equal_notional':
        n = len(pos) + len(neg)
        if n == 0:
            return out
        mag = 1.0 / n
        for t in pos:
            out[t] = mag
        for t in neg:
            out[t] = -mag
        return out
    # equal_notional_half_half
    if not pos and not neg:
        return out
    if not pos:
        mag = 1.0 / len(neg)
        for t in neg:
            out[t] = -mag
        return out
    if not neg:
        mag = 1.0 / len(pos)
        for t in pos:
            out[t] = mag
        return out
    ml = 0.5 / len(pos)
    ms = 0.5 / len(neg)
    for t in pos:
        out[t] = ml
    for t in neg:
        out[t] = -ms
    return out


def _signed_etf_regression_strategy(
    pred_df,
    demean=True,
    normalize='gross_one',
    min_abs_sum=1e-8,
):
    """
    回归模型预测的下期收益（或打分）：每日在 ETF 截面上 demean，再归一化为有符号权重。
    normalize:
      - gross_one: sum(|w|)=1，权重与去均值后打分成比例
      - none: 仅 demean，不缩放（保留模型输出量级）
      - equal_notional: sum(|w|)=1，每个标的 |w| 相同（多空腿名义等额，与 n 成反比）
      - equal_notional_half_half: sum(|w|)=1，多头侧总权重 0.5 均分、空头侧总权重 0.5 均分（仅多或仅空时退化为该侧均分）
    """
    dates = sorted(pred_df.index)
    all_cols = pred_df.columns.tolist()
    rows = []
    for date in dates:
        row = pred_df.loc[date]
        v = pd.to_numeric(row, errors='coerce').replace([np.inf, -np.inf], np.nan)
        valid = v.notna()
        if not valid.any():
            rows.append(_row_from_weights(all_cols, {}))
            continue
        s = v[valid]
        x = s.values.astype(np.float64)
        if demean:
            x = x - np.nanmean(x)
        w = pd.Series(x, index=s.index)
        if normalize == 'gross_one':
            g = np.nansum(np.abs(w.values))
            if g > min_abs_sum:
                w = w / g
            else:
                w = w * 0.0
        elif normalize == 'none':
            pass
        elif normalize in ('equal_notional', 'equal_notional_half_half'):
            eq = _signed_equal_notional_weights(w, normalize)
            out = {c: 0.0 for c in all_cols}
            for t, val in eq.items():
                out[t] = float(val)
            rows.append(_row_from_weights(all_cols, out))
            continue
        else:
            raise ValueError(
                f"SignedEtfRegressionStrategy: unknown normalize={normalize!r} "
                f"(expect gross_one|none|equal_notional|equal_notional_half_half)"
            )
        out = {c: 0.0 for c in all_cols}
        for t, val in w.items():
            out[str(t)] = float(val)
        rows.append(_row_from_weights(all_cols, out))
    return pd.DataFrame(rows, index=dates, columns=all_cols)


def generate_hold(pred_df, config, project_root=None):
    """根据策略生成 hold DataFrame"""
    strategy = config.get('strategy', 'TopkStrategy')
    topk = config.get('topk', 20)
    stop_loss_cfg = config.get('stop_loss')
    index_pool_parsed = _parse_index_pool_config(config)

    max_per_class = config.get('max_stocks_per_class') or config.get('max_stocks_per_industry')
    if max_per_class is not None:
        max_per_class = int(max_per_class)
    class_type = config.get('class_type', config.get('industry_type', 'industry'))
    ticker_to_class = {}
    date_to_ticker_to_indices = {}
    if max_per_class and max_per_class > 0:
        usim_path = config.get('usim_path')
        if class_type in ('industry', 'trindustry'):
            if usim_path and Path(usim_path).exists():
                ticker_to_class = _load_industry_mapping(usim_path, pred_df, industry_type=class_type)
                if not ticker_to_class:
                    import warnings
                    warnings.warn(
                        f"max_stocks_per_class={max_per_class} class_type={class_type} 已配置，但 usim_path 下未找到 industry/{class_type}.npy，类约束不生效"
                    )
            else:
                import warnings
                warnings.warn(
                    f"max_stocks_per_class={max_per_class} class_type={class_type} 已配置，但 usim_path 无效或未配置，类约束不生效。请配置 usim_path"
                )
        elif class_type == 'index':
            class_indices = config.get('class_indices', [])
            if not class_indices and index_pool_parsed:
                class_indices = index_pool_parsed[1]
            if isinstance(class_indices, str):
                class_indices = [class_indices]
            if class_indices and usim_path and Path(usim_path).exists():
                date_to_ticker_to_indices = _load_index_class_mapping(usim_path, pred_df, class_indices)
                if not date_to_ticker_to_indices:
                    import warnings
                    warnings.warn(
                        f"max_stocks_per_class={max_per_class} class_type=index 已配置，但未加载到指数数据，类约束不生效"
                    )
            else:
                import warnings
                warnings.warn(
                    f"max_stocks_per_class={max_per_class} class_type=index 已配置，但 class_indices 或 usim_path 无效，类约束不生效"
                )

    price_df = None
    if stop_loss_cfg and stop_loss_cfg.get('enabled'):
        usim_path = config.get('usim_path')
        if not usim_path or not Path(usim_path).exists():
            raise ValueError(
                f"止损已启用但 usim_path 无效: {usim_path}，请配置 usim_path 或禁用 stop_loss"
            )
        cost_type = (stop_loss_cfg or {}).get('cost_price_type', 'open')
        price_df = _load_price_data(usim_path, pred_df, cost_price_type=cost_type)

    index_pool_mask = None
    if index_pool_parsed:
        mode, indices = index_pool_parsed
        usim_path = config.get('usim_path')
        if not usim_path and (indices and any(i not in _CODE_BASED_INDICES for i in indices)):
            import warnings
            warnings.warn(
                "index_pool 包含数据型指数但 usim_path 未配置，将仅使用规则型指数"
            )
        index_pool_mask, _ = _load_index_pool_mask(usim_path or '', pred_df, mode, indices)

    ind_kw = {
        'ticker_to_class': ticker_to_class,
        'date_to_ticker_to_indices': date_to_ticker_to_indices if date_to_ticker_to_indices else None,
        'max_per_class': max_per_class,
        'index_pool_mask': index_pool_mask,
    }

    vol_df = None
    use_vol_scaling = False
    vol_floor = 1e-6
    vs = config.get('vol_scaling') or {}
    if vs.get('enabled'):
        usim_p = config.get('usim_path')
        if not usim_p or not Path(usim_p).exists():
            import warnings
            warnings.warn('vol_scaling.enabled 但 usim_path 无效，跳过波动率缩放')
        else:
            try:
                wnd = int(vs.get('window', 20))
                src = str(vs.get('source', 'close')).lower()
                vol_floor = float(vs.get('floor', 1e-6))
                vol_df = _load_roll_vol_df(usim_p, pred_df, window=wnd, source=src)
                use_vol_scaling = True
            except FileNotFoundError as e:
                import warnings
                warnings.warn(f'vol_scaling: {e}，跳过波动率缩放')

    sk = config.get('strategy_kwargs') or {}
    wm_kwargs = config.get('weight_method_kwargs') or sk.get('weight_method_kwargs') or {}
    weight_method = config.get('weight_method', 'equal')
    port_kw = {
        'weight_method_kwargs': wm_kwargs,
        'vol_df': vol_df,
        'use_vol_scaling': use_vol_scaling,
        'vol_floor': vol_floor,
    }
    abs_cfg = config.get('absolute_filter') or {}
    style_cfg = config.get('style_constraint') or {}
    style_ticker_to_style = _build_style_map(style_cfg)
    style_max_per_style = style_cfg.get('max_per_style')
    style_monitor = {}
    ext_kw = {
        'absolute_filter': abs_cfg,
        'style_ticker_to_style': style_ticker_to_style,
        'style_max_per_style': style_max_per_style,
        'style_monitor': style_monitor,
    }

    if strategy == 'TopkStrategy':
        return _topk_strategy(
            pred_df, topk, weight_method,
            price_df=price_df, stop_loss_cfg=stop_loss_cfg, **ind_kw, **port_kw, **ext_kw
        )
    if strategy == 'TopkDropoutStrategy':
        n_drop = sk.get('n_drop', config.get('n_drop', 5))
        return _topk_dropout_strategy(
            pred_df, topk, n_drop,
            price_df=price_df, stop_loss_cfg=stop_loss_cfg,
            weight_method=weight_method, **ind_kw, **port_kw, **ext_kw
        )
    if strategy == 'TopkLongOnlyStrategy':
        tk = int(sk.get('topk', config.get('topk', 3)))
        return _topk_long_only_strategy(
            pred_df, tk, weight_method=weight_method, **ind_kw, **port_kw, **ext_kw
        )
    if strategy == 'TopkLongShortStrategy':
        tk = int(sk.get('topk', config.get('topk', 3)))
        tk_tail = int(sk.get('tailk', config.get('tailk', tk)))
        return _topk_long_short_strategy(pred_df, tk, tk_tail, **ind_kw)
    if strategy in ('SignedEtfRegressionStrategy', 'SignedIndexRegressionStrategy'):
        sk = config.get('strategy_kwargs') or {}
        return _signed_etf_regression_strategy(
            pred_df,
            demean=sk.get('demean', True),
            normalize=sk.get('normalize', 'gross_one'),
            min_abs_sum=float(sk.get('min_abs_sum', 1e-8)),
        )
    raise ValueError(
        f"strategy 必须是 TopkStrategy、TopkLongOnlyStrategy、TopkLongShortStrategy、TopkDropoutStrategy、"
        f"SignedEtfRegressionStrategy 或 SignedIndexRegressionStrategy，当前: {strategy}"
    )


def _apply_signal_smooth(pred_df, config):
    """对加权后的 signal 进行平滑（可选）"""
    n_date = config.get('signal_smooth_n') or config.get('n_date')
    if n_date and int(n_date) > 0:
        n = int(n_date)
        pred_df = pred_df.rolling(n, min_periods=1).mean()
    return pred_df


def _print_style_summary(hold_df, style_cfg):
    """基于最终持仓输出风格集中度统计。"""
    if not isinstance(style_cfg, dict) or not style_cfg.get('enabled'):
        return
    ticker_to_style = _build_style_map(style_cfg)
    if not ticker_to_style:
        return
    max_per_style = int(style_cfg.get('max_per_style', 0) or 0)
    if max_per_style <= 0:
        return
    days = 0
    breach_days = 0
    for _, row in hold_df.iterrows():
        cnt = {}
        has_pos = False
        for t, w in row.items():
            if not np.isfinite(w) or float(w) <= 0:
                continue
            has_pos = True
            sty = ticker_to_style.get(str(t))
            if sty:
                cnt[sty] = cnt.get(sty, 0) + 1
        if not has_pos:
            continue
        days += 1
        if any(v > max_per_style for v in cnt.values()):
            breach_days += 1
    if days > 0:
        print(
            f"  [style_constraint] realized_breach_days={breach_days}/{days} "
            f"({breach_days / days * 100:.2f}%), max_per_style={max_per_style}"
        )


def run(config, project_root_=None):
    """运行 hold 生成，返回 (hold_df, output_path)"""
    root = project_root_ or project_root
    resolve_paths(config, root)
    pred_df = load_pred(
        pred_path=config.get('pred_path'),
        pred_signals=config.get('pred_signals'),
        project_root=root,
    )
    pred_df = _apply_signal_smooth(pred_df, config)
    hold_df = generate_hold(pred_df, config, project_root=root)
    _print_style_summary(hold_df, config.get('style_constraint') or {})
    output_dir = Path(config.get('hold_output_dir', root / 'run_dir' / 'offline' / str(config.get('date', '')) / 'holds'))
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / config.get('hold_output', 'hold_top.csv')
    hold_df.to_csv(output_path)
    print(f"  Hold 已保存: {output_path} ({len(hold_df)} 天)")

    # 若配置了 hold_sync_dir，复制到同步目录（用于同步到 Windows 端）
    hold_sync_dir = config.get('hold_sync_dir')
    if hold_sync_dir:
        import shutil
        sync_dir = Path(hold_sync_dir)
        if not sync_dir.is_absolute():
            sync_dir = root / sync_dir
        sync_dir.mkdir(parents=True, exist_ok=True)
        sync_path = sync_dir / config.get('hold_output', 'hold_top.csv')
        shutil.copy2(output_path, sync_path)
        print(f"  Hold 已复制到同步目录: {sync_path}")

    return hold_df, str(output_path)


def main():
    parser = argparse.ArgumentParser(description='Hold 生成（不依赖 qlib）')
    parser.add_argument('--config', type=str, required=True, help='YAML 配置')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
    resolve_paths(config, project_root)
    strategy = config.get('strategy', 'TopkStrategy')
    stop_cfg = config.get('stop_loss') or {}
    stop_msg = ""
    if stop_cfg.get('enabled'):
        stop_msg = f", stop_loss=on (pct={stop_cfg.get('pct_threshold', -0.05)}, cost={stop_cfg.get('cost_price_type', 'open')})"
    max_per_class = config.get('max_stocks_per_class') or config.get('max_stocks_per_industry')
    if max_per_class and int(max_per_class) > 0:
        class_type = config.get('class_type', config.get('industry_type', 'industry'))
        stop_msg += f", max_stocks_per_class={max_per_class}({class_type})"
    idx_pool = _parse_index_pool_config(config)
    if idx_pool:
        mode, indices = idx_pool
        stop_msg += f", index_pool={mode}:{indices}"
    vs = config.get('vol_scaling') or {}
    if vs.get('enabled'):
        stop_msg += f", vol_scaling=w{vs.get('window', 20)}:{vs.get('source', 'close')}"
    wm = config.get('weight_method', 'equal')
    if wm and wm != 'equal':
        stop_msg += f", weight_method={wm}"
    print(f"[hold_generator] strategy={strategy}{stop_msg}, 不依赖 qlib")
    run(config, project_root)


if __name__ == '__main__':
    main()
