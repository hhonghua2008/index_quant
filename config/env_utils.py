"""
环境变量工具：从 .env 加载配置，避免敏感信息（如 TUSHARE_TOKEN）硬编码到代码中。
"""
import os
from pathlib import Path

# 项目根目录
_project_root = Path(__file__).resolve().parent.parent

# 加载 .env 到 os.environ（若存在）
def _load_dotenv():
    env_path = _project_root / '.env'
    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
        except ImportError:
            pass  # python-dotenv 未安装时，仅依赖已设置的环境变量

_load_dotenv()


def get_tushare_token():
    """
    从环境变量 TUSHARE_TOKEN 获取 tushare token。
    应在 .env 中配置：TUSHARE_TOKEN=your_token_here
    
    Returns:
        str: token 字符串，若未配置则返回 None
    """
    return os.environ.get('TUSHARE_TOKEN')


def require_tushare_token():
    """
    获取 tushare token，若未配置则抛出 ValueError。
    
    Returns:
        str: token 字符串
    """
    token = get_tushare_token()
    if not token or not token.strip():
        raise ValueError(
            "TUSHARE_TOKEN 未配置。请在项目根目录创建 .env 文件并添加：\n"
            "  TUSHARE_TOKEN=your_token_here\n"
            "或设置环境变量 TUSHARE_TOKEN。"
        )
    return token.strip()
