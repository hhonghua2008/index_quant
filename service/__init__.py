"""
交易执行服务

支持 Futu（富途）和 Huatai（华泰 QMT），统一流程：
hold_top -> 目标仓位 -> 集合竞价先卖后买 -> 开盘后市价补单
"""

# Lazy import: FutuWrapper 仅在 futu_trader 使用时加载，避免 broker=huatai 时加载 futu/protobuf
def __getattr__(name):
    if name in ("FutuWrapper", "MarketType", "VWAPData", "OrderInfo"):
        from .FutuWrapper import FutuWrapper, MarketType, VWAPData, OrderInfo
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["FutuWrapper", "MarketType", "VWAPData", "OrderInfo"]
