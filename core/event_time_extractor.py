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
    """事件时间提取器。"""

    # 常见日期格式正则
    DATE_PATTERNS = [
        # 2026-06-01, 2026/06/01, 2026.06.01
        (r'(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})', 'ymd'),
        # 2026年6月1日, 2026年06月01日
        (r'(\d{4})年(\d{1,2})月(\d{1,2})日', 'ymd'),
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

    def extract(self, event_text: str) -> dict[str, Any]:
        """从事件文本中提取时间信息。

        Args:
            event_text: 事件文本。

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

        # 1. 尝试提取完整日期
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
                        direction = match.group(1)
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

        # 2. 尝试从上下文推断（如"于5月31日发布"）
        context_match = re.search(r'于\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日', text)
        if context_match:
            try:
                month = int(context_match.group(1))
                day = int(context_match.group(2))
                year = now.year
                dt = datetime(year, month, day)
                if dt > now + timedelta(days=1):
                    dt = datetime(year - 1, month, day)
                return {
                    "event_date": dt,
                    "event_date_str": dt.strftime("%Y-%m-%d"),
                    "confidence": 0.75,
                    "source": f"上下文中推断日期: {context_match.group(0)}",
                    "needs_user_input": False,
                }
            except ValueError:
                pass

        # 3. 未提取到日期
        logger.info("未能从事件文本中提取到日期")
        return {
            "event_date": None,
            "event_date_str": "",
            "confidence": 0.0,
            "source": "未提取到日期",
            "needs_user_input": True,
        }
