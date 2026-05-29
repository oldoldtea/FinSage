"""数据清洗与标准化模块。

提供对采集数据的清洗、去重、去噪和标准化处理。
"""

import hashlib
import re
from datetime import datetime
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class DataCleaner:
    """数据清洗器。

    对财经文本数据进行统一的清洗和标准化处理。
    """

    # 常见噪声模式
    _NOISE_PATTERNS = [
        r"\[\d+\]",  # 引用标记如 [1]
        r"\(\d+\)",  # 括号数字
        r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}",  # 时间戳（保留但标准化）
        r"\s+",  # 多余空白
    ]

    def __init__(self) -> None:
        """初始化清洗器。"""
        self._seen_hashes: set[str] = set()

    def clean_text(self, text: str) -> str:
        """清洗文本内容。

        执行以下操作：
        - 去除首尾空白
        - 统一换行符
        - 去除控制字符
        - 去除多余空白
        - 去除 HTML 标签残留

        Args:
            text: 原始文本。

        Returns:
            清洗后的文本。
        """
        if not text:
            return ""

        # 统一换行符
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 去除控制字符（保留换行和制表）
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # 去除 HTML 标签
        text = re.sub(r"<[^>]+>", "", text)

        # 去除 HTML 实体
        text = re.sub(r"&\w+;|&#\d+;", " ", text)

        # 去除 URL（保留为占位符）
        text = re.sub(r"https?://\S+", "[链接]", text)

        # 合并多余空白
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def normalize_timestamp(self, timestamp_str: str) -> str:
        """标准化时间戳。

        将各种格式的时间字符串统一为 ISO 格式。

        Args:
            timestamp_str: 原始时间字符串。

        Returns:
            ISO 格式时间字符串，解析失败则返回原值。
        """
        if not timestamp_str:
            return ""

        formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y%m%d%H%M%S",
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%Y%m%d",
            "%Y年%m月%d日 %H:%M:%S",
            "%Y年%m月%d日",
        ]

        for fmt in formats:
            try:
                dt = datetime.strptime(timestamp_str.strip(), fmt)
                return dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue

        # 尝试正则提取
        match = re.search(r"(\d{4})[-/年]?(\d{1,2})[-/月]?(\d{1,2})", timestamp_str)
        if match:
            year, month, day = match.groups()
            try:
                dt = datetime(int(year), int(month), int(day))
                return dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                pass

        logger.warning(f"无法解析时间戳: {timestamp_str}")
        return timestamp_str

    def deduplicate(self, items: list[dict[str, Any]], key_field: str = "title") -> list[dict[str, Any]]:
        """基于内容哈希的去重。

        Args:
            items: 数据项列表。
            key_field: 用于去重的关键字段。

        Returns:
            去重后的列表。
        """
        unique_items = []
        for item in items:
            key = str(item.get(key_field, ""))
            if not key:
                continue

            # 计算清洗后内容的哈希
            cleaned = self.clean_text(key)
            hash_val = hashlib.md5(cleaned.encode("utf-8")).hexdigest()

            if hash_val not in self._seen_hashes:
                self._seen_hashes.add(hash_val)
                unique_items.append(item)

        logger.info(f"去重: {len(items)} -> {len(unique_items)}")
        return unique_items

    def clean_news_item(self, item: dict[str, Any]) -> dict[str, Any] | None:
        """清洗单条新闻/公告数据。

        Args:
            item: 原始数据字典。

        Returns:
            清洗后的字典，清洗失败返回 None。
        """
        if not isinstance(item, dict):
            return None

        try:
            cleaned = {
                "source": str(item.get("source", "")),
                "title": self.clean_text(str(item.get("title", ""))),
                "content": self.clean_text(str(item.get("content", ""))),
                "url": str(item.get("url", "")),
                "publish_time": self.normalize_timestamp(str(item.get("publish_time", ""))),
            }

            # 如果标题和内容都为空，丢弃
            if not cleaned["title"] and not cleaned["content"]:
                return None

            # 保留原始扩展字段
            for key in item:
                if key not in cleaned:
                    cleaned[key] = item[key]

            return cleaned
        except Exception as e:
            logger.warning(f"新闻项清洗失败: {e}")
            return None

    def clean_news_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """批量清洗新闻/公告数据。

        Args:
            items: 原始数据列表。

        Returns:
            清洗并去重后的列表。
        """
        cleaned = []
        for item in items:
            result = self.clean_news_item(item)
            if result:
                cleaned.append(result)

        return self.deduplicate(cleaned, key_field="title")

    def reset_deduplication(self) -> None:
        """重置去重缓存。

        在每次新的采集任务前调用，避免跨任务去重。
        """
        self._seen_hashes.clear()
        logger.info("去重缓存已重置")
