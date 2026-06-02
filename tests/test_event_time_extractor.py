"""事件时间提取模块测试。"""

import pytest
from datetime import datetime

from core.event_time_extractor import EventTimeExtractor


class TestEventTimeExtractor:
    """测试事件时间提取器。"""

    @pytest.fixture
    def extractor(self):
        """提供提取器实例。"""
        return EventTimeExtractor()

    def test_extract_full_date_ymd(self, extractor):
        """测试提取完整日期（年月日）。"""
        result = extractor.extract("2026年5月30日，宁德时代发布固态电池技术突破")
        assert result["event_date"] == datetime(2026, 5, 30)
        assert result["event_date_str"] == "2026-05-30"
        assert result["confidence"] == 0.9
        assert result["needs_user_input"] is False

    def test_extract_date_dash(self, extractor):
        """测试提取横线分隔日期。"""
        result = extractor.extract("2026-05-30，宁德时代发布固态电池技术突破")
        assert result["event_date"] == datetime(2026, 5, 30)
        assert result["confidence"] == 0.9

    def test_extract_date_slash(self, extractor):
        """测试提取斜杠分隔日期。"""
        result = extractor.extract("2026/05/30，宁德时代发布固态电池技术突破")
        assert result["event_date"] == datetime(2026, 5, 30)

    def test_extract_date_dot(self, extractor):
        """测试提取点分隔日期。"""
        result = extractor.extract("2026.05.30，宁德时代发布固态电池技术突破")
        assert result["event_date"] == datetime(2026, 5, 30)

    def test_extract_month_day_only(self, extractor):
        """测试提取只有月日的日期。"""
        result = extractor.extract("5月30日，宁德时代发布固态电池技术突破")
        assert result["event_date"] is not None
        assert result["confidence"] == 0.7
        assert result["needs_user_input"] is False

    def test_extract_relative_today(self, extractor):
        """测试提取"今天"。"""
        result = extractor.extract("今天，宁德时代发布固态电池技术突破")
        assert result["event_date"] is not None
        assert result["confidence"] == 0.95

    def test_extract_relative_yesterday(self, extractor):
        """测试提取"昨天"。"""
        result = extractor.extract("昨天，宁德时代发布固态电池技术突破")
        assert result["event_date"] is not None
        # 昨天 = 今天 - 1天（只比较日期部分）
        from datetime import timedelta
        expected = (datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)).date()
        assert result["event_date"].date() == expected

    def test_extract_no_date(self, extractor):
        """测试无日期文本。"""
        result = extractor.extract("宁德时代发布固态电池技术突破")
        assert result["event_date"] is None
        assert result["confidence"] == 0.0
        assert result["needs_user_input"] is True

    def test_extract_context_date(self, extractor):
        """测试从上下文中提取日期。"""
        result = extractor.extract("宁德时代于5月30日发布固态电池技术突破")
        assert result["event_date"] is not None
        assert result["confidence"] >= 0.7

    def test_extract_empty_text(self, extractor):
        """测试空文本。"""
        result = extractor.extract("")
        assert result["event_date"] is None
        assert result["needs_user_input"] is True
