"""多源数据采集器模块。

提供 A 股实时行情、新闻和公告的采集功能，支持 AkShare 主数据源和 Tushare 降级。
"""

import time
from abc import ABC, abstractmethod
from typing import Any

import akshare as ak
import requests
import tushare as ts

from utils.logger import get_logger
from utils.validators import ValidationError, validate_stock_code

logger = get_logger()


class DataSourceError(Exception):
    """数据源异常。"""

    pass


class BaseDataSource(ABC):
    """数据源抽象基类。

    所有数据源实现必须继承此类，确保接口一致性。
    """

    def __init__(self, name: str, priority: int = 99) -> None:
        """初始化数据源。

        Args:
            name: 数据源名称。
            priority: 优先级，数字越小优先级越高。
        """
        self.name = name
        self.priority = priority

    @abstractmethod
    def get_realtime_quote(self, stock_code: str) -> dict[str, Any]:
        """获取实时行情。

        Args:
            stock_code: 股票代码。

        Returns:
            行情数据字典。
        """
        ...

    @abstractmethod
    def get_news(self, limit: int = 20) -> list[dict[str, Any]]:
        """获取最新新闻。

        Args:
            limit: 返回条数上限。

        Returns:
            新闻列表。
        """
        ...

    @abstractmethod
    def get_announcements(self, stock_code: str, limit: int = 10) -> list[dict[str, Any]]:
        """获取公司公告。

        Args:
            stock_code: 股票代码。
            limit: 返回条数上限。

        Returns:
            公告列表。
        """
        ...

    def health_check(self) -> bool:
        """健康检查。

        Returns:
            数据源是否可用。
        """
        return True


class AkShareDataSource(BaseDataSource):
    """AkShare 数据源实现。

    使用开源免费接口获取 A 股行情和财经新闻。
    """

    def __init__(self) -> None:
        """初始化 AkShare 数据源。"""
        super().__init__(name="akshare", priority=1)

    def get_realtime_quote(self, stock_code: str) -> dict[str, Any]:
        """获取 A 股实时行情。

        优化：使用单只股票接口替代全市场扫描，提升性能。

        Args:
            stock_code: 6 位数字股票代码，如 "600519"。

        Returns:
            包含最新价、涨跌幅、成交量等字段的字典。

        Raises:
            DataSourceError: 当接口调用失败时抛出。
        """
        code = validate_stock_code(stock_code)
        try:
            # 去除后缀，AkShare 使用纯数字代码
            pure_code = code.split(".")[0] if "." in code else code

            # 优化：使用单只股票历史接口获取最新数据，避免全表扫描
            df = ak.stock_zh_a_hist(
                symbol=pure_code,
                period="daily",
                start_date=(
                    __import__("datetime").datetime.now()
                    - __import__("datetime").timedelta(days=7)
                ).strftime("%Y%m%d"),
                end_date=__import__("datetime").datetime.now().strftime("%Y%m%d"),
                adjust="",
            )

            if df is None or df.empty:
                # 降级：使用全市场接口（仅作为后备）
                df = ak.stock_zh_a_spot_em()
                row = df[df["代码"] == pure_code]
                if row.empty:
                    raise DataSourceError(f"未找到股票 {code} 的行情数据")
                data = row.iloc[0]
                return {
                    "source": self.name,
                    "stock_code": pure_code,
                    "name": str(data.get("名称", "")),
                    "latest_price": float(data.get("最新价", 0)),
                    "change_pct": float(data.get("涨跌幅", 0)),
                    "change_amount": float(data.get("涨跌额", 0)),
                    "volume": int(data.get("成交量", 0)),
                    "turnover": float(data.get("成交额", 0)),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }

            # 使用历史数据最新一行
            data = df.iloc[-1]
            prev_data = df.iloc[-2] if len(df) > 1 else data
            prev_close = float(prev_data.get("收盘", data.get("开盘", 0)))
            close_price = float(data.get("收盘", 0))
            change_pct = (
                ((close_price - prev_close) / prev_close * 100)
                if prev_close > 0
                else 0.0
            )

            return {
                "source": self.name,
                "stock_code": pure_code,
                "name": "",  # 历史接口不返回名称
                "latest_price": close_price,
                "change_pct": round(change_pct, 2),
                "change_amount": round(close_price - prev_close, 2),
                "volume": int(data.get("成交量", 0)),
                "turnover": float(data.get("成交额", 0)),
                "timestamp": str(data.get("日期", time.strftime("%Y-%m-%d"))),
            }
        except ValidationError:
            raise
        except DataSourceError:
            raise
        except Exception as e:
            logger.error(f"AkShare 获取行情失败: {e}")
            raise DataSourceError(f"AkShare 行情获取失败: {e}")

    def get_news(self, limit: int = 20) -> list[dict[str, Any]]:
        """获取财联社实时新闻。

        Args:
            limit: 返回条数上限。

        Returns:
            新闻列表，每条包含标题、内容、时间等字段。
        """
        try:
            df = ak.stock_zt_pool_em(date=time.strftime("%Y%m%d"))
            # 财联社新闻接口
            df_news = ak.stock_news_em()
            news_list = []
            for _, row in df_news.head(limit).iterrows():
                news_list.append(
                    {
                        "source": self.name,
                        "title": str(row.get("title", "")),
                        "content": str(row.get("content", "")),
                        "url": str(row.get("url", "")),
                        "publish_time": str(row.get("datetime", "")),
                    }
                )
            return news_list
        except Exception as e:
            logger.error(f"AkShare 获取新闻失败: {e}")
            # 降级：返回空列表
            return []

    def get_announcements(self, stock_code: str, limit: int = 10) -> list[dict[str, Any]]:
        """获取个股公告。

        Args:
            stock_code: 股票代码。
            limit: 返回条数上限。

        Returns:
            公告列表。
        """
        code = validate_stock_code(stock_code)
        try:
            pure_code = code.split(".")[0] if "." in code else code
            df = ak.stock_notice_report(symbol=pure_code)
            announcements = []
            for _, row in df.head(limit).iterrows():
                announcements.append(
                    {
                        "source": self.name,
                        "stock_code": pure_code,
                        "title": str(row.get("公告标题", "")),
                        "type": str(row.get("公告类型", "")),
                        "url": str(row.get("公告链接", "")),
                        "publish_time": str(row.get("公告日期", "")),
                    }
                )
            return announcements
        except Exception as e:
            logger.error(f"AkShare 获取公告失败: {e}")
            return []

    def health_check(self) -> bool:
        """检查 AkShare 是否可用。

        使用 stock_zh_index_daily 接口进行健康检查，
        避免 stock_zh_a_spot_em 因服务端限流导致误判不可用。
        """
        try:
            ak.stock_zh_index_daily(symbol="sh000001")
            return True
        except Exception as e:
            logger.warning(f"AkShare 健康检查失败: {e}")
            return False


class TushareDataSource(BaseDataSource):
    """Tushare 数据源实现。

    作为 AkShare 的降级备用数据源，需要配置 Token。
    """

    def __init__(self, token: str | None = None) -> None:
        """初始化 Tushare 数据源。

        Args:
            token: Tushare Pro API Token。
        """
        super().__init__(name="tushare", priority=2)
        self.token = token
        self._pro = None
        if token:
            try:
                ts.set_token(token)
                self._pro = ts.pro_api()
            except Exception as e:
                logger.warning(f"Tushare 初始化失败: {e}")

    def get_realtime_quote(self, stock_code: str) -> dict[str, Any]:
        """获取实时行情（Tushare 日线数据，非实时）。

        Args:
            stock_code: 股票代码。

        Returns:
            行情数据字典。
        """
        if not self._pro:
            raise DataSourceError("Tushare 未初始化，请检查 Token 配置")

        code = validate_stock_code(stock_code)
        try:
            pure_code = code.split(".")[0] if "." in code else code
            # Tushare 需要带后缀的代码
            ts_code = f"{pure_code}.SH" if pure_code.startswith(("6", "9")) else f"{pure_code}.SZ"
            df = self._pro.daily(ts_code=ts_code, limit=1)
            if df.empty:
                raise DataSourceError(f"未找到股票 {code} 的数据")

            data = df.iloc[0]
            return {
                "source": self.name,
                "stock_code": pure_code,
                "latest_price": float(data.get("close", 0)),
                "change_pct": round(
                    (float(data.get("close", 0)) - float(data.get("pre_close", 0)))
                    / float(data.get("pre_close", 1))
                    * 100,
                    2,
                ),
                "volume": int(data.get("vol", 0)),
                "turnover": float(data.get("amount", 0)),
                "timestamp": str(data.get("trade_date", "")),
            }
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Tushare 获取行情失败: {e}")
            raise DataSourceError(f"Tushare 行情获取失败: {e}")

    def get_news(self, limit: int = 20) -> list[dict[str, Any]]:
        """获取新闻（Tushare 主要提供公告，新闻支持有限）。"""
        logger.warning("Tushare 新闻接口支持有限，建议优先使用 AkShare")
        return []

    def get_announcements(self, stock_code: str, limit: int = 10) -> list[dict[str, Any]]:
        """获取公司公告。

        Args:
            stock_code: 股票代码。
            limit: 返回条数上限。

        Returns:
            公告列表。
        """
        if not self._pro:
            raise DataSourceError("Tushare 未初始化")

        code = validate_stock_code(stock_code)
        try:
            pure_code = code.split(".")[0] if "." in code else code
            ts_code = f"{pure_code}.SH" if pure_code.startswith(("6", "9")) else f"{pure_code}.SZ"
            df = self._pro.anns(ts_code=ts_code, limit=limit)
            if df is None or df.empty:
                return []

            announcements = []
            for _, row in df.iterrows():
                announcements.append(
                    {
                        "source": self.name,
                        "stock_code": pure_code,
                        "title": str(row.get("title", "")),
                        "type": str(row.get("type", "")),
                        "url": str(row.get("url", "")),
                        "publish_time": str(row.get("ann_date", "")),
                    }
                )
            return announcements
        except Exception as e:
            logger.error(f"Tushare 获取公告失败: {e}")
            return []

    def health_check(self) -> bool:
        """检查 Tushare 是否可用。"""
        return self._pro is not None


class DataCollector:
    """数据采集器。

    管理多个数据源，按优先级自动选择和降级。
    """

    def __init__(self) -> None:
        """初始化采集器。"""
        self._sources: list[BaseDataSource] = []
        self._register_default_sources()

    def _register_default_sources(self) -> None:
        """注册默认数据源。"""
        from config import settings

        # AkShare（主数据源，免费）
        ak_source = AkShareDataSource()
        if ak_source.health_check():
            self.register(ak_source)
            logger.info("AkShare 数据源已注册")
        else:
            logger.warning("AkShare 不可用")

        # Tushare（降级备用）
        tushare_token = settings.get("data.sources", [])
        token = None
        for src in tushare_token:
            if src.get("name") == "tushare":
                token = src.get("token")
                break

        if token:
            ts_source = TushareDataSource(token=token)
            if ts_source.health_check():
                self.register(ts_source)
                logger.info("Tushare 数据源已注册")
            else:
                logger.warning("Tushare 初始化失败")

    def register(self, source: BaseDataSource) -> None:
        """注册数据源。

        Args:
            source: 数据源实例。
        """
        self._sources.append(source)
        self._sources.sort(key=lambda s: s.priority)

    def get_realtime_quote(self, stock_code: str) -> dict[str, Any]:
        """获取实时行情，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码。

        Returns:
            行情数据。

        Raises:
            DataSourceError: 当所有数据源都失败时抛出。
        """
        errors = []
        for source in self._sources:
            try:
                logger.info(f"尝试从 {source.name} 获取行情: {stock_code}")
                return source.get_realtime_quote(stock_code)
            except Exception as e:
                errors.append(f"{source.name}: {e}")
                logger.warning(f"{source.name} 获取行情失败: {e}")
                continue

        raise DataSourceError(f"所有数据源均失败: {'; '.join(errors)}")

    def get_news(self, limit: int = 20) -> list[dict[str, Any]]:
        """获取新闻，自动按优先级尝试数据源。

        Args:
            limit: 返回条数上限。

        Returns:
            新闻列表。
        """
        for source in self._sources:
            try:
                news = source.get_news(limit=limit)
                if news:
                    return news
            except Exception as e:
                logger.warning(f"{source.name} 获取新闻失败: {e}")
                continue
        return []

    def get_announcements(self, stock_code: str, limit: int = 10) -> list[dict[str, Any]]:
        """获取公告，自动按优先级尝试数据源。

        Args:
            stock_code: 股票代码。
            limit: 返回条数上限。

        Returns:
            公告列表。
        """
        for source in self._sources:
            try:
                announcements = source.get_announcements(stock_code, limit=limit)
                if announcements:
                    return announcements
            except Exception as e:
                logger.warning(f"{source.name} 获取公告失败: {e}")
                continue
        return []
