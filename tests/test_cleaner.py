"""数据清洗模块单元测试。"""

import pytest

from data.cleaner import DataCleaner


class TestDataCleaner:
    """测试数据清洗器。"""

    @pytest.fixture
    def cleaner(self):
        """提供清洗器实例。"""
        return DataCleaner()

    def test_clean_text_basic(self, cleaner):
        """测试基础文本清洗。"""
        text = "  这是   一段\t有\n多余  空白  的文本  "
        result = cleaner.clean_text(text)
        assert "  " not in result
        assert result.startswith("这是")
        assert result.endswith("文本")

    def test_clean_text_html_tags(self, cleaner):
        """测试 HTML 标签去除。"""
        text = "<p>这是一段<b>加粗</b>文本</p>"
        result = cleaner.clean_text(text)
        assert "<p>" not in result
        assert "<b>" not in result
        assert "加粗" in result

    def test_clean_text_urls(self, cleaner):
        """测试 URL 替换。"""
        text = "查看详情 https://example.com/news/123"
        result = cleaner.clean_text(text)
        assert "https://" not in result
        assert "[链接]" in result

    def test_clean_text_control_chars(self, cleaner):
        """测试控制字符去除。"""
        text = "文本\x00\x01\x02内容"
        result = cleaner.clean_text(text)
        assert "\x00" not in result

    def test_normalize_timestamp_iso(self, cleaner):
        """测试 ISO 格式时间标准化。"""
        result = cleaner.normalize_timestamp("2024-01-15 14:30:00")
        assert result == "2024-01-15 14:30:00"

    def test_normalize_timestamp_chinese(self, cleaner):
        """测试中文格式时间标准化。"""
        result = cleaner.normalize_timestamp("2024年1月15日")
        assert result == "2024-01-15 00:00:00"

    def test_normalize_timestamp_invalid(self, cleaner):
        """测试无效时间返回原值。"""
        text = "不是时间"
        result = cleaner.normalize_timestamp(text)
        assert result == text

    def test_deduplicate(self, cleaner):
        """测试去重功能。"""
        items = [
            {"title": "新闻1", "content": "内容1"},
            {"title": "新闻2", "content": "内容2"},
            {"title": "新闻1", "content": "重复内容"},
        ]
        result = cleaner.deduplicate(items)
        assert len(result) == 2

    def test_clean_news_item(self, cleaner):
        """测试单条新闻清洗。"""
        item = {
            "source": "test",
            "title": "  标题  ",
            "content": "<p>内容</p>",
            "url": "https://example.com",
            "publish_time": "2024年1月15日",
        }
        result = cleaner.clean_news_item(item)
        assert result["title"] == "标题"
        assert "<p>" not in result["content"]
        assert "2024-01-15" in result["publish_time"]

    def test_clean_news_item_empty(self, cleaner):
        """测试空内容新闻返回 None。"""
        item = {"title": "", "content": ""}
        result = cleaner.clean_news_item(item)
        assert result is None

    def test_reset_deduplication(self, cleaner):
        """测试重置去重缓存。"""
        items = [{"title": "新闻1"}]
        cleaner.deduplicate(items)
        assert len(cleaner._seen_hashes) > 0
        cleaner.reset_deduplication()
        assert len(cleaner._seen_hashes) == 0
