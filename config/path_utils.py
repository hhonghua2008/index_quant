"""
Cross-platform path utilities for Linux and Windows.
Use when passing paths to config, eval(), or other string-parsing contexts
to avoid Windows backslash escape (e.g. \\202 -> octal).
"""
from pathlib import Path


def normalize_path(path):
    """
    Normalize path for safe use across platforms.
    Returns forward slashes (works on both Linux and Windows).
    """
    p = Path(path) if not isinstance(path, Path) else path
    return p.as_posix()
