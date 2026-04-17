


from sig2hold.utils.utils import ConstTuple


class FormulaConst:
    NAME = ConstTuple("name", None)
    #CS_TICKERS = ConstTuple("cs_tickers", None)
    #RULER_CS_TICKERS = ConstTuple("ruler_cs_tickers", None)
    BACKDAYS = ConstTuple("backdays", None)
    UNIV = ConstTuple("univ", None)
    IGNORE_REBUILD = ConstTuple("ignore_rebuild", False)
    REBUILDING = ConstTuple("rebuilding", False)
    PERIODIC_TIMEFLOW = ConstTuple("periodic_timeflow", None)
    
    BOUND = ConstTuple("bound", None)
    LOOSE_FAC = ConstTuple("loose_factor", 1.)
    MAX_LOOSE_TIMES = ConstTuple("max_loose_times", None)


class BarraFormulaConst:
    HEDGE_TYPE = ConstTuple("hedge", None)
    BARRA_FAC = ConstTuple("barra_factors", None)
    INDUSTRY = ConstTuple("industry", "zxsector")
    MA_LEN = ConstTuple("ma_len", 5)
    OUTPUT_ARRAY = ConstTuple("output_array", False)
    IND_IDX = ConstTuple("ind_idx", None)
    LOOSE_BOUND = ConstTuple("loose_bound", False)
    DYNAMIC_BOOk = ConstTuple("dynamic_book", False)



















class VolatilityFormulaConst:
    HEDGE_TYPE = ConstTuple("hedge", None)
    RISK_TYPE = ConstTuple("risk_type", "TRISK")
    DYNAMIC_BOOk = ConstTuple("dynamic_book", False)











class SlippageFormulaConst:
    CAPITAL = ConstTuple("capital", None)
    CAPITAL_UNIT = ConstTuple("capital_unit", 1.)
    MA_LEN = ConstTuple("ma_len", 5)
    POW_TVR = ConstTuple("power_tvr", 1.0)
    POW_VOLUME = ConstTuple("power_volume", 1.)
#    VOLUME_PATH = ConstTuple("volume_path", "BaseData/tvrvalue.npy")
    VOLUME_PATH = ConstTuple("volume_path", "BaseData/tvr.npy")
    OUTPUT_ARRAY = ConstTuple("output_array", False)
    RISK_TYPE = ConstTuple("risk_type", None)


class HoldCostFormulaConst:
    CAPITAL = ConstTuple("capital", None)
    CAPITAL_UNIT = ConstTuple("capital_unit", 1.)

    BOUND = ConstTuple("bound", None)
    COUNT_BOOK = ConstTuple("count_book", True)

    MA_LEN = ConstTuple("ma_len", 5)
    POW_VOLUME = ConstTuple("power_volume", 1.)
    POW_HOLD = ConstTuple("power_hold", 1.)
#    VOLUME_PATH = ConstTuple("volume_path", "BaseData/tvrvalue.npy")
    VOLUME_PATH = ConstTuple("volume_path", "BaseData/tvr.npy")
    OUTPUT_ARRAY = ConstTuple("output_array", False)


class TotalHoldFormulaConst:
    ABS = ConstTuple("abs", True)


