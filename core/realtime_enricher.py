"""实时数据增强模块。

在事件分析前，自动获取股票的近期行情数据、相关新闻和公告，
注入到分析上下文中，提升分析的实时性和针对性。
"""

from datetime import datetime, timedelta
from typing import Any

from data.collector import DataCollector
from knowledge.indexer import DocumentIndexer
from knowledge.vector_store import VectorStore
from utils.logger import get_logger
from utils.stock_resolver import extract_stock_from_text, get_stock_quote

logger = get_logger()


class RealTimeDataEnricher:
    """实时数据增强器。

    为事件分析提供实时行情、近期走势、相关新闻等数据增强。
    """

    def __init__(
        self,
        data_collector: DataCollector | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        """初始化增强器。

        Args:
            data_collector: 数据采集器实例。
            vector_store: 向量存储实例（用于检索历史新闻）。
        """
        self.collector = data_collector or DataCollector()
        self.vector_store = vector_store or VectorStore()

    def enrich(
        self,
        event_text: str,
        stock_code: str | None = None,
    ) -> dict[str, Any]:
        """增强事件文本，注入实时数据。

        Args:
            event_text: 原始事件文本。
            stock_code: 股票代码（可选，未提供时自动识别）。

        Returns:
            包含增强后文本和元数据的字典。
        """
        # 1. 识别股票
        if not stock_code:
            stock_info = extract_stock_from_text(event_text)
            if stock_info:
                stock_code = stock_info[0]

        enrichments = {
            "stock_code": stock_code,
            "quote": None,
            "recent_trend": None,
            "related_news": [],
            "announcements": [],
        }

        if not stock_code:
            return {
                "enriched_text": event_text,
                **enrichments,
            }

        # 2. 获取实时行情
        try:
            quote = get_stock_quote(stock_code)
            enrichments["quote"] = quote
        except Exception as e:
            logger.warning(f"获取 {stock_code} 行情失败: {e}")

        # 3. 获取近期走势（近20日K线）
        try:
            trend = self._get_recent_trend(stock_code)
            enrichments["recent_trend"] = trend
        except Exception as e:
            logger.warning(f"获取 {stock_code} 走势失败: {e}")

        # 4. 获取相关新闻
        try:
            news = self._get_related_news(stock_code)
            enrichments["related_news"] = news
        except Exception as e:
            logger.warning(f"获取 {stock_code} 新闻失败: {e}")

        # 5. 获取公司公告
        try:
            anns = self._get_recent_announcements(stock_code)
            enrichments["announcements"] = anns
        except Exception as e:
            logger.warning(f"获取 {stock_code} 公告失败: {e}")

        # 6. 构建增强文本
        enriched_text = self._build_enriched_text(event_text, enrichments)

        return {
            "enriched_text": enriched_text,
            **enrichments,
        }

    def _get_recent_trend(self, stock_code: str, days: int = 20) -> dict[str, Any] | None:
        """获取近期走势数据。

        Args:
            stock_code: 6位股票代码。
            days: 获取天数。

        Returns:
            走势数据字典。
        """
        try:
            import akshare as ak

            exchange = "sh" if stock_code.startswith(("6", "9")) else "sz"
            end = datetime.now()
            start = end - timedelta(days=days + 10)  # 多取几天避免节假日

            df = ak.stock_zh_a_daily(
                symbol=f"{exchange}{stock_code}",
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"),
                adjust="qfq",
            )

            if df.empty or len(df) < 5:
                return None

            # 计算技术指标
            latest = df.iloc[-1]
            prev = df.iloc[-2]
            week_ago = df.iloc[-6] if len(df) >= 6 else df.iloc[0]
            month_ago = df.iloc[0]

            # 计算均线
            df["ma5"] = df["close"].rolling(window=5).mean()
            df["ma10"] = df["close"].rolling(window=10).mean()
            df["ma20"] = df["close"].rolling(window=20).mean()

            latest_ma = df.iloc[-1]

            # 计算涨跌幅
            change_1d = (latest["close"] - prev["close"]) / prev["close"] * 100
            change_5d = (latest["close"] - week_ago["close"]) / week_ago["close"] * 100
            change_20d = (latest["close"] - month_ago["close"]) / month_ago["close"] * 100

            # 成交量趋势
            vol_avg_5 = df["volume"].tail(5).mean()
            vol_avg_20 = df["volume"].tail(20).mean()
            vol_ratio = vol_avg_5 / vol_avg_20 if vol_avg_20 > 0 else 1.0

            return {
                "latest_close": round(latest["close"], 2),
                "latest_change_pct": round(change_1d, 2),
                "change_5d_pct": round(change_5d, 2),
                "change_20d_pct": round(change_20d, 2),
                "ma5": round(latest_ma["ma5"], 2),
                "ma10": round(latest_ma["ma10"], 2),
                "ma20": round(latest_ma["ma20"], 2),
                "volume_ratio": round(vol_ratio, 2),
                "high_20d": round(df["high"].tail(20).max(), 2),
                "low_20d": round(df["low"].tail(20).min(), 2),
                "data_date": str(latest["date"]),
            }
        except Exception as e:
            logger.warning(f"获取走势数据失败: {e}")
            return None

    def _get_related_news(self, stock_code: str, limit: int = 5) -> list[dict[str, Any]]:
        """获取相关新闻。

        Args:
            stock_code: 股票代码。
            limit: 返回条数。

        Returns:
            新闻列表。
        """
        try:
            # 尝试从数据源获取
            for source in self.collector._sources:
                try:
                    news = source.get_news(limit=limit * 2)
                    # 简单过滤：包含股票代码或相关关键词的新闻
                    filtered = [
                        n for n in news
                        if stock_code in str(n.get("title", "")) or
                        stock_code in str(n.get("content", ""))
                    ]
                    if filtered:
                        return filtered[:limit]
                except Exception:
                    continue
            return []
        except Exception:
            return []

    def _get_recent_announcements(
        self, stock_code: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        """获取近期公告。

        Args:
            stock_code: 股票代码。
            limit: 返回条数。

        Returns:
            公告列表。
        """
        try:
            for source in self.collector._sources:
                try:
                    return source.get_announcements(stock_code, limit=limit)
                except Exception:
                    continue
            return []
        except Exception:
            return []

    def _build_enriched_text(
        self,
        event_text: str,
        enrichments: dict[str, Any],
    ) -> str:
        """构建增强后的事件文本。

        Args:
            event_text: 原始事件文本。
            enrichments: 增强数据。

        Returns:
            增强后的文本。
        """
        parts = [f"【用户提问】\n{event_text}\n"]

        # 行情数据
        quote = enrichments.get("quote")
        if quote:
            parts.append(
                f"【实时行情】\n"
                f"最新价: {quote['close']:.2f} 元\n"
                f"涨跌: {quote['change']:+.2f} 元 ({quote['change_pct']:+.2f}%)\n"
                f"开盘: {quote['open']:.2f}  最高: {quote['high']:.2f}  最低: {quote['low']:.2f}\n"
                f"成交量: {quote['volume']:,} 手  换手率: {quote['turnover']:.2f}%\n"
                f"数据日期: {quote['date']}\n"
            )

        # 近期走势
        trend = enrichments.get("recent_trend")
        if trend:
            ma_status = []
            if trend["latest_close"] > trend["ma5"]:
                ma_status.append("站上5日线")
            if trend["latest_close"] > trend["ma10"]:
                ma_status.append("站上10日线")
            if trend["latest_close"] > trend["ma20"]:
                ma_status.append("站上20日线")

            parts.append(
                f"【近期走势（近20日）】\n"
                f"1日涨跌: {trend['latest_change_pct']:+.2f}%\n"
                f"5日涨跌: {trend['change_5d_pct']:+.2f}%\n"
                f"20日涨跌: {trend['change_20d_pct']:+.2f}%\n"
                f"5日线: {trend['ma5']:.2f}  10日线: {trend['ma10']:.2f}  20日线: {trend['ma20']:.2f}\n"
                f"均线状态: {', '.join(ma_status) if ma_status else '均线下方的弱势状态'}\n"
                f"20日区间: {trend['low_20d']:.2f} - {trend['high_20d']:.2f}\n"
                f"量能比(5日/20日): {trend['volume_ratio']:.2f}\n"
            )

        # 相关新闻
        news = enrichments.get("related_news", [])
        if news:
            parts.append("【近期相关新闻】\n")
            for i, n in enumerate(news[:3], 1):
                parts.append(f"{i}. {n.get('title', '无标题')}\n")
            parts.append("")

        # 近期公告
        anns = enrichments.get("announcements", [])
        if anns:
            parts.append("【近期公告】\n")
            for i, a in enumerate(anns[:2], 1):
                parts.append(f"{i}. {a.get('title', '无标题')} ({a.get('type', '')})\n")
            parts.append("")

        parts.append(
            "【分析要求】\n"
            "请基于以上实时行情数据、技术走势和新闻公告，给出具体的分析结论。\n"
            "要求：\n"
            "1. 结合具体股价和涨跌幅给出判断\n"
            "2. 参考均线系统给出技术面分析\n"
            "3. 如有相关新闻/公告，分析其影响\n"
            "4. 给出明确的利好/利空判断和置信度\n"
            "5. 给出具体的关联板块（而非泛泛的行业名称）\n"
        )

        return "\n".join(parts)
