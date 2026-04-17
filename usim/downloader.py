# 向后兼容：Downloader 已迁移至 downloader 模块
# 使用 from downloader.downloader import Downloader
from downloader.downloader import Downloader

__all__ = ['Downloader']
