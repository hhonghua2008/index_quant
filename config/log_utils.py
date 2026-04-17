"""
Logging utilities. Cross-platform path handling for Linux and Windows.
"""
import logging
import os
import sys

from config.path_utils import normalize_path


def get_logger(log_filename, default_path='./config/logging.conf', default_level=logging.INFO):
    """
    Get root logger with console and file handlers.
    Uses programmatic setup to avoid config eval() path escape issues on Windows.
    """
    log_path = normalize_path(log_filename)

    # Ensure log directory exists
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # Programmatic setup - no fileConfig eval(), avoids \202 etc. escape on Windows
    log_format = '%(asctime)s | %(thread)d | %(levelname)s | %(module)s | %(lineno)d | %(message)s'
    formatter = logging.Formatter(log_format)

    logger = logging.getLogger()
    logger.setLevel(default_level)
    logger.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler - path used directly, no config parsing
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
