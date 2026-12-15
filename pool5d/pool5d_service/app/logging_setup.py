"""日志：控制台 + 按大小轮转的文件（沿用 Kronos 服务的格式），连接串里的凭据一律打码。"""
from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_CREDENTIALS = re.compile(r"(mongodb(?:\+srv)?://)[^@\s/]+@")
_INSTALLED: list[logging.Handler] = []


def scrub(text: str) -> str:
    """mongodb://user:pass@host -> mongodb://***@host。只动连接串里的 userinfo 段。"""
    return _CREDENTIALS.sub(r"\1***@", text)


class RedactingFormatter(logging.Formatter):
    """整条日志格式化之后（连异常堆栈一起）打码，再交给 handler 输出。"""

    def format(self, record: logging.LogRecord) -> str:
        return scrub(super().format(record))


def setup_logging(log_dir: Path, level: str = "INFO", filename: str = "pool5d_service.log") -> None:
    """装控制台 + 文件两个 handler。重复调用时先关掉上一次装的（文件句柄不能泄漏），别的 handler 不动。"""
    global _INSTALLED
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for handler in _INSTALLED:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    console = logging.StreamHandler()
    console.setFormatter(RedactingFormatter(_FORMAT))
    file_handler = RotatingFileHandler(log_dir / filename, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    file_handler.setFormatter(RedactingFormatter(_FORMAT))
    for handler in (console, file_handler):
        root.addHandler(handler)
    _INSTALLED = [console, file_handler]

    # 第三方库里话多的几个
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
