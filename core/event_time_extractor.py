"""事件时间提取模块。

从事件文本中提取发生时间，支持多种日期格式。
提取不到时返回 None，由上层决定是否询问用户。
"""

import re
from datetime import datetime, timedelta
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class EventTimeExtractor:
    """事件时间提取器。

    支持从文本中提取多种日期格式，包括：
    - 完整日期：2026-06-01、2026年6月1日
    - 月日：6月1日（自动补全年份）
    - 相对日期：今天、昨天、前天
    - 周引用：本周一、上周五
    - 事件名称+年份：COMPUTEX 2026、GTC 2026、CES 2026 等
    - URL 日期：URL 中的 /2026-06/01/ 或 /20260601/ 格式
    - 上下文组合：事件名中的年份 + 文本中的月日
    """

    # 常见日期格式正则
    DATE_PATTERNS = [
        # 2026年6月1日, 2026年06月01日（中文格式，最高优先级）
        (r'(\d{4})年(\d{1,2})月(\d{1,2})日', 'ymd'),
        # 2026-06-01, 2026/06/01, 2026.06.01（标准日期格式）
        # 注意：此模式放在 md 之前，优先匹配完整日期
        (r'(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})', 'ymd'),
        # 6月1日, 06月01日（缺省年份，使用当前年）
        (r'(\d{1,2})月(\d{1,2})日', 'md'),
        # 6/1, 06/01（缺省年份）
        (r'(\d{1,2})/(\d{1,2})', 'md'),
        # 6-1, 06-01（缺省年份）
        (r'(\d{1,2})-(\d{1,2})', 'md'),
        # 今天、昨天、前天
        (r'(今天|昨日|昨天|前天)', 'relative'),
        # 上周X、本周X
        (r'(上|本)周([一二三四五六日])', 'week'),
    ]

    # 相对日期映射
    RELATIVE_DAYS = {
        '今天': 0,
        '昨天': -1,
        '昨日': -1,
        '前天': -2,
    }

    WEEKDAY_MAP = {
        '一': 0, '二': 1, '三': 2, '四': 3,
        '五': 4, '六': 5, '日': 6, '天': 6,
    }

    # 已知科技事件及其典型日期（用于事件名称+年份推断）
    # 格式: 事件关键词 -> (月份, 日期, 置信度, 描述)
    KNOWN_EVENTS = {
        'computex': (6, None, 0.3, 'COMPUTEX 通常在6月'),
        'ces': (1, None, 0.3, 'CES 通常在1月'),
        'gtc': (None, None, 0.2, 'GTC 日期不固定，需结合上下文'),
        '苹果发布会': (9, None, 0.3, '苹果秋季发布会通常在9月'),
        'wwdc': (6, None, 0.3, 'WWDC 通常在6月'),
        'google io': (5, None, 0.3, 'Google I/O 通常在5月'),
        'build': (5, None, 0.3, 'Microsoft Build 通常在5月'),
    }

    # URL 日期模式
    URL_DATE_PATTERNS = [
        # /2026/06/01/
        (r'/(\d{4})/(\d{2})/(\d{2})/', 'url_ymd'),
        # /20260601/ 或 /20260601_ 或 /20260601.html (日期格式，非ID)
        (r'/(\d{4})(\d{2})(\d{2})(?:[_/]|\.html|\.htm)', 'url_ymd'),
        # /news/20260601140830.html (时间戳格式)
        (r'/(\d{4})(\d{2})(\d{2})\d{4,}\.', 'url_ymd'),
        # /2026-06/ 年月路径（注意：不能匹配 /2026-06/1371557.html 中的1371557部分）
        (r'/(\d{4})-(\d{2})/', 'url_ym'),
    ]

    def extract(self, event_text: str) -> dict[str, Any]:
        """从事件文本中提取时间信息。

        Args:
            event_text: 事件文本（可能包含 URL）。

        Returns:
            {
                "event_date": datetime | None,  # 事件发生日期
                "event_date_str": str,          # 格式化日期字符串
                "confidence": float,            # 提取置信度 0-1
                "source": str,                  # 提取来源描述
                "needs_user_input": bool,       # 是否需要用户输入
            }
        """
        text = event_text.strip()
        now = datetime.now()

        # 1. 尝试从 URL 中提取日期（高优先级，避免 URL 路径被显式日期模式误匹配）
        result = self._extract_url_date(text, now)
        if result:
            return result

        # 2. 尝试提取完整日期（中文格式优先）
        result = self._extract_explicit_date(text, now)
        if result:
            return result

        # 3. 尝试上下文组合推断（事件名中的年份 + 文本中的月日）
        result = self._extract_context_combined(text, now)
        if result:
            return result

        # 4. 尝试从已知事件名称+年份推断
        result = self._extract_event_year(text, now)
        if result:
            return result

        # 5. 未提取到日期
        logger.info("未能从事件文本中提取到日期")
        return {
            "event_date": None,
            "event_date_str": "",
            "confidence": 0.0,
            "source": "未提取到日期",
            "needs_user_input": True,
        }

    def _extract_explicit_date(self, text: str, now: datetime) -> dict[str, Any] | None:
        """提取显式日期（ymd, md, relative, week）。"""
        for pattern, fmt in self.DATE_PATTERNS:
            match = re.search(pattern, text)
            if match:
                try:
                    if fmt == 'ymd':
                        year = int(match.group(1))
                        month = int(match.group(2))
                        day = int(match.group(3))
                        dt = datetime(year, month, day)
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": 0.9,
                            "source": f"文本中提取到日期: {match.group(0)}",
                            "needs_user_input": False,
                        }
                    elif fmt == 'md':
                        month = int(match.group(1))
                        day = int(match.group(2))
                        year = now.year
                        dt = datetime(year, month, day)
                        # 如果提取的日期在未来，可能是去年的
                        if dt > now + timedelta(days=1):
                            dt = datetime(year - 1, month, day)
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": 0.7,
                            "source": f"文本中提取到月日: {match.group(0)}，补全年份为{dt.year}",
                            "needs_user_input": False,
                        }
                    elif fmt == 'relative':
                        key = match.group(1)
                        days = self.RELATIVE_DAYS.get(key, 0)
                        dt = now + timedelta(days=days)
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": 0.95,
                            "source": f"文本中提取到相对日期: {key}",
                            "needs_user_input": False,
                        }
                    elif fmt == 'week':
                        # 简化处理：本周/上周
                        dt = now
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": 0.5,
                            "source": f"文本中提取到相对周: {match.group(0)}，使用当前日期",
                            "needs_user_input": True,
                        }
                except ValueError:
                    continue
        return None

    def _extract_url_date(self, text: str, now: datetime) -> dict[str, Any] | None:
        """从 URL 中提取日期。"""
        for pattern, fmt in self.URL_DATE_PATTERNS:
            match = re.search(pattern, text)
            if match:
                try:
                    if fmt == 'url_ymd':
                        year = int(match.group(1))
                        month = int(match.group(2))
                        day = int(match.group(3))
                        dt = datetime(year, month, day)
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": 0.6,
                            "source": f"从 URL 中推断日期: {match.group(0)}",
                            "needs_user_input": False,
                        }
                    elif fmt == 'url_ym':
                        year = int(match.group(1))
                        month = int(match.group(2))
                        # 只有年月，使用月初
                        dt = datetime(year, month, 1)
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": 0.4,
                            "source": f"从 URL 中推断年月: {match.group(0)}，使用当月1日",
                            "needs_user_input": True,
                        }
                except ValueError:
                    continue
        return None

    def _extract_context_combined(self, text: str, now: datetime) -> dict[str, Any] | None:
        """上下文组合推断：事件名中的年份 + 文本中的月日。"""
        # 先找年份（在事件名称附近，如 "GTC台北2026"、"COMPUTEX 2026"）
        year_match = re.search(r'(\d{4})', text)
        if not year_match:
            return None

        year_str = year_match.group(1)
        year = int(year_str)

        # 再找月日（在文本其他位置）
        md_match = re.search(r'(\d{1,2})月(\d{1,2})日', text)
        if not md_match:
            # 也尝试数字格式
            md_match = re.search(r'(\d{1,2})/(\d{1,2})', text)
        if not md_match:
            md_match = re.search(r'(\d{1,2})-(\d{1,2})', text)

        if md_match:
            try:
                month = int(md_match.group(1))
                day = int(md_match.group(2))
                dt = datetime(year, month, day)
                return {
                    "event_date": dt,
                    "event_date_str": dt.strftime("%Y-%m-%d"),
                    "confidence": 0.65,
                    "source": f"组合推断: 事件名中的年份{year} + 文本中的月日{md_match.group(0)}",
                    "needs_user_input": False,
                }
            except ValueError:
                pass
        return None

    def _extract_event_year(self, text: str, now: datetime) -> dict[str, Any] | None:
        """从已知事件名称+年份推断大致日期。"""
        text_lower = text.lower()

        for event_key, (month, day, confidence, desc) in self.KNOWN_EVENTS.items():
            if event_key in text_lower:
                # 查找年份
                year_match = re.search(r'(\d{4})', text)
                if year_match:
                    year = int(year_match.group(1))
                    try:
                        if month and day:
                            dt = datetime(year, month, day)
                        elif month:
                            # 只知道月份，使用该月1日
                            dt = datetime(year, month, 1)
                        else:
                            # 完全不知道，使用当年1月1日
                            dt = datetime(year, 1, 1)
                        return {
                            "event_date": dt,
                            "event_date_str": dt.strftime("%Y-%m-%d"),
                            "confidence": confidence,
                            "source": f"从已知事件推断: {desc} ({event_key} {year})",
                            "needs_user_input": True if not day else False,
                        }
                    except ValueError:
                        continue
        return None
