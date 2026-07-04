"""多源数据采集器模块（兼容层）。

提供向后兼容的 DataCollector 接口，底层委托给 DataSourceManager。

新代码建议直接使用：
    from data.source_manager import data_source_manager
    data_source_manager.get_realtime_quote("600519")
"""

import functools
import time
from typing import Any, Callable

from data.source_manager import DataSourceManager, data_source_manager
from data.sources import (
    AkShareDataSource,
    BaseDataSource,
    DataSourceError,
    TushareDataSource,
)
from utils.logger import get_logger
from utils.validators import ValidationError, validate_stock_code

logger = get_logger()


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 10.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable:
    """带指数退避的重试装饰器。

    Args:
        max_retries: 最大重试次数。
        base_delay: 基础延迟（秒）。
        max_delay: 最大延迟（秒）。
        exceptions: 需要捕获的异常类型。

    Returns:
        装饰器函数。
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            f"{func.__name__} 第 {attempt + 1} 次尝试失败: {e}, "
                            f"{delay:.1f}秒后重试..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"{func.__name__} 重试 {max_retries} 次后仍失败: {e}"
                        )
            raise last_exception  # type: ignore[misc]
        return wrapper
    return decorator


class DataCollector:
    """数据采集器（兼容层）。

    管理多个数据源，按优先级自动选择和降级。
    底层委托给 DataSourceManager。

    新代码建议直接使用 DataSourceManager：
        from data.source_manager import data_source_manager
        quote = data_source_manager.get_realtime_quote("600519")
    """

    def __init__(self) -> None:
        """初始化采集器。"""
        self._manager = data_source_manager
        self._legacy_sources: list[BaseDataSource] = []

    def _register_default_sources(self) -> None:
        """注册默认数据源（已废弃，由 DataSourceManager 处理）。"""
        logger.debug("DataCollector._register_default_sources 已废弃，"
                     "数据源由 DataSourceManager 统一管理")

    def register(self, source: BaseDataSource) -> None:
        """注册数据源（委托给 DataSourceManager）。"""
        self._manager.register(source)

    def get_realtime_quote(self, stock_code: str) -> dict[str, Any]:
        """获取实时行情，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码。

        Returns:
            行情数据。

        Raises:
            DataSourceError: 当所有数据源都失败时抛出。
        """
        return self._manager.get_realtime_quote(stock_code)

    def get_kline_data(
        self,
        stock_code: str,
        start_date: str = "",
        end_date: str = "",
        freq: str = "daily",
    ) -> list[dict[str, Any]]:
        """获取K线数据，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码。
            start_date: 开始日期 YYYYMMDD。
            end_date: 结束日期 YYYYMMDD。
            freq: 频率 daily/weekly/monthly。

        Returns:
            K线数据列表。
        """
        return self._manager.get_kline_data(stock_code, start_date, end_date, freq)

    def get_news(self, stock_code: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """获取新闻，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码，为空时获取全市场新闻。
            limit: 返回条数上限。

        Returns:
            新闻列表。
        """
        return self._manager.get_news(stock_code, limit)

    def get_announcements(
        self, stock_code: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """获取公告，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码。
            limit: 返回条数上限。

        Returns:
            公告列表。
        """
        return self._manager.get_announcements(stock_code, limit)

    def get_fund_flow(
        self, stock_code: str, days: int = 20
    ) -> list[dict[str, Any]]:
        """获取资金流向，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码。
            days: 天数。

        Returns:
            资金流向列表。
        """
        return self._manager.get_fund_flow(stock_code, days)

    def get_stats(self) -> dict[str, Any]:
        """获取数据源统计信息。"""
        return self._manager.get_stats()


# 保持向后兼容的导出
__all__ = [
    "DataCollector",
    "DataSourceError",
    "BaseDataSource",
    "AkShareDataSource",
    "TushareDataSource",
    "retry_with_backoff",
    "data_source_manager",
    "DataSourceManager",
]
