from sig2hold.utils.utils import ConstTuple


class RunnerConst:
    SIGNAL = ConstTuple("signal", None)
    SIGNAL_WEIGHT = ConstTuple("signal_weight", None)
    SIGNAL_BACKDAYS = ConstTuple("signal_backdays", 1)

    CAPITAL = ConstTuple("capital", 0.)
    HEDGE = ConstTuple("hedge", "ZZ500")
    TRANSACTION_COST = ConstTuple("transaction_cost", 0.5)
    NUM_TRIES_TO_SOLVE = ConstTuple("num_tries_to_solve", 5)

    PERIOD_IN_A_DAY = ConstTuple("period_in_a_day", 1)
    DIRTY_PERIOD_ID = ConstTuple("dirty_period_id", [])
    PEARSON = ConstTuple("pearson", {})
    PEARSON_MAX_BACKDAYS = ConstTuple("max_backdays", None)
    PEARSON_UNIV_PATH = ConstTuple("univ_path", None)
    PEARSON_VOLATILITY_TYPE = ConstTuple("volatility", "TRISK")
    PEARSON_COMMISSION_FEE = ConstTuple("commission_fee", 7e-4)
    PEARSON_UNIV_TYPE_DAILY = ConstTuple("univ_type", "ALLEF")


    PEARSON_RETURN_TYPE_DAILY = ConstTuple("return_type", "return")




    PEARSON_UNAME = ConstTuple("uname", "univequity")

    EXPOSURES_DEFS = ConstTuple("exposure_defs", {})
    EXPOSURES_TYPE = ConstTuple("type", None)
    FORMULATION = ConstTuple("formulation", {})
    CONSTRAINTS = ConstTuple("constraints", {})

    RESULT_TO = ConstTuple("result_to", None)

    


    METRIC = ConstTuple("metric", None)


    SOLVER_CONFIG = ConstTuple("solver_config", {})
    DAILY_SOLVER_TYPE = ConstTuple("type", "DailyEnv")

    SOLVER_PARAMS = ConstTuple("params", {})


    DIONYSIOS_CONFIG = ConstTuple("dionysios_config", None)

    # Data paths
    TVR_PATH = ConstTuple("tvr_path", "BaseData/amount.npy")
    CLOSE_PRICE_PATH = ConstTuple("close_price_path", "BaseData/close.npy")
    PREV_CLOSE_PRICE_PATH = ConstTuple("prev_close_price_path", "BaseData/close_prev.npy")
    
    # TVR and trading parameters
    TVR_UNIT_MULTIPLIER = ConstTuple("tvr_unit_multiplier", 1000)  # TVR数据单位转换倍数
    TVR_LIMIT = ConstTuple("tvr_limit", 0.05)  # TVR限制比例（±5%）
    
    # Signal processing parameters
    SIGNAL_CLIP_MIN = ConstTuple("signal_clip_min", -10.0)
    SIGNAL_CLIP_MAX = ConstTuple("signal_clip_max", 10.0)
    
    # Share rounding parameters
    SHARE_ROUND_UNIT = ConstTuple("share_round_unit", 100)  # 股数取整单位（100股）
    
    # Stock selection parameters
    MAX_STOCKS = ConstTuple("max_stocks", None)  # 最大持仓股票数量（None表示不限制）


RUNNER_UNIV_DICT = {
    "DailyRunner" : "SimpleDailyUniv",
    "SimpleRunner" : "SimpleDailyUniv",
}


