"""日志配置模块。

提供统一的日志记录器配置，支持文件和控制台双输出。
"""

import sys
from pathlib import Path

from loguru import logger


def setup_logger(
    log_level: str = "INFO",
    log_file: str | None = None,
    rotation: str = "10 MB",
    retention: str = "7 days",
) -> None:
    """配置全局日志记录器。

    Args:
        log_level: 日志级别，可选 DEBUG/INFO/WARNING/ERROR/CRITICAL。
        log_file: 日志文件路径，为 None 时仅输出到控制台。
        rotation: 日志文件轮转大小。
        retention: 日志文件保留时间。
    """
    logger.remove()

    # 控制台输出格式
    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )
    logger.add(sys.stderr, level=log_level, format=console_format, colorize=True)

    # 文件输出
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_format = (
            "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
            "{name}:{function}:{line} - {message}"
        )
        logger.add(
            log_file,
            level=log_level,
            format=file_format,
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
        )


def get_logger():
    """获取配置好的日志记录器实例。"""
    return logger
