"""Agent 结果缓存和导出单元测试。"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.agent import EventAnalysisAgent, ResultCache


class TestResultCache:
    """测试分析结果缓存。"""

    @pytest.fixture
    def temp_cache(self):
        """提供临时缓存。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = ResultCache(cache_db_path=f"{tmpdir}/cache.db", default_ttl=2)
            yield cache
            cache.clear()

    def test_cache_hit(self, temp_cache):
        """测试缓存命中。"""
        result = {"success": True, "sentiment": "利好"}
        temp_cache.set("测试事件", result)

        cached = temp_cache.get("测试事件")
        assert cached == result

    def test_cache_miss(self, temp_cache):
        """测试缓存未命中。"""
        assert temp_cache.get("不存在") is None

    def test_cache_ttl(self, temp_cache):
        """测试缓存过期。"""
        import time

        temp_cache.set("事件", {"data": "test"}, ttl=1)
        assert temp_cache.get("事件") is not None
        time.sleep(2)
        assert temp_cache.get("事件") is None

    def test_cache_hash_consistency(self, temp_cache):
        """测试相同文本产生相同哈希。"""
        temp_cache.set("相同文本", {"a": 1})
        assert temp_cache.get("相同文本") == {"a": 1}


class TestAgentExport:
    """测试 Agent 导出功能。"""

    @pytest.fixture
    def mock_agent(self):
        """创建 Mock Agent。"""
        agent = EventAnalysisAgent.__new__(EventAnalysisAgent)
        agent.llm = MagicMock()
        agent.analyzer = MagicMock()
        agent.collector = MagicMock()
        agent.rag = MagicMock()
        agent.classifier = MagicMock()
        agent.thinking_store = MagicMock()
        agent.conflict_resolver = MagicMock()
        agent.dynamic = MagicMock()
        agent._result_cache = None
        return agent

    def test_export_json(self, mock_agent):
        """测试 JSON 导出。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            results = [
                {"success": True, "sentiment": "利好"},
                {"success": False, "error": "失败"},
            ]
            path = mock_agent.export_results(results, f"{tmpdir}/out.json", "json")

            with open(path) as f:
                loaded = json.load(f)
            assert len(loaded) == 2

    def test_export_csv(self, mock_agent):
        """测试 CSV 导出。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            results = [
                {"success": True, "sentiment": "利好"},
                {"success": False, "error": "失败"},
            ]
            path = mock_agent.export_results(results, f"{tmpdir}/out.csv", "csv")

            content = Path(path).read_text()
            assert "success" in content
            assert "sentiment" in content

    def test_export_md(self, mock_agent):
        """测试 Markdown 导出。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            results = [
                {"success": True, "formatted_output": "分析结果"},
            ]
            path = mock_agent.export_results(results, f"{tmpdir}/out.md", "md")

            content = Path(path).read_text()
            assert "# 批量分析结果" in content
            assert "分析结果" in content

    def test_export_invalid_format(self, mock_agent):
        """测试无效格式抛出异常。"""
        with pytest.raises(Exception):
            mock_agent.export_results([], "out.xml", "xml")
