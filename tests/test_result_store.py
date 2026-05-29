"""分析结果存储单元测试。"""

import tempfile
import time

import pytest

from data.result_store import AnalysisResult, ResultStore


class TestResultStore:
    """测试分析结果存储。"""

    @pytest.fixture
    def temp_store(self):
        """提供临时存储。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ResultStore(db_path=f"{tmpdir}/results.db")
            yield store
            store.clear()

    def test_save_and_get(self, temp_store):
        """测试保存和读取。"""
        result = AnalysisResult(
            event_text="央行降准",
            sentiment="利好",
            confidence=0.85,
            horizon="medium",
            stock_code="600519",
            logic={"direct": "流动性改善"},
        )
        temp_store.save(result)

        loaded = temp_store.get(result.result_id)
        assert loaded is not None
        assert loaded.event_text == "央行降准"
        assert loaded.sentiment == "利好"
        assert loaded.confidence == 0.85
        assert loaded.stock_code == "600519"
        assert loaded.logic["direct"] == "流动性改善"

    def test_query_by_sentiment(self, temp_store):
        """测试按情感查询。"""
        temp_store.save(AnalysisResult(event_text="A", sentiment="利好"))
        temp_store.save(AnalysisResult(event_text="B", sentiment="利空"))
        temp_store.save(AnalysisResult(event_text="C", sentiment="利好"))

        results = temp_store.query(sentiment="利好")
        assert len(results) == 2
        assert all(r.sentiment == "利好" for r in results)

    def test_query_by_horizon(self, temp_store):
        """测试按时间周期查询。"""
        temp_store.save(AnalysisResult(event_text="A", horizon="short"))
        temp_store.save(AnalysisResult(event_text="B", horizon="long"))

        results = temp_store.query(horizon="short")
        assert len(results) == 1
        assert results[0].horizon == "short"

    def test_query_by_time_range(self, temp_store):
        """测试按时间范围查询。"""
        now = time.time()
        temp_store.save(AnalysisResult(event_text="A", created_at=now - 3600))
        temp_store.save(AnalysisResult(event_text="B", created_at=now - 60))

        results = temp_store.query(start_time=now - 120)
        assert len(results) == 1
        assert results[0].event_text == "B"

    def test_query_pagination(self, temp_store):
        """测试分页。"""
        for i in range(5):
            temp_store.save(AnalysisResult(event_text=f"事件{i}"))

        results = temp_store.query(limit=2, offset=0)
        assert len(results) == 2

        results = temp_store.query(limit=2, offset=2)
        assert len(results) == 2

    def test_stats(self, temp_store):
        """测试统计。"""
        temp_store.save(AnalysisResult(sentiment="利好", confidence=0.8, elapsed_seconds=1.0))
        temp_store.save(AnalysisResult(sentiment="利空", confidence=0.6, elapsed_seconds=2.0))
        temp_store.save(AnalysisResult(sentiment="利好", confidence=0.9, elapsed_seconds=1.5))

        stats = temp_store.get_stats()
        assert stats["total_results"] == 3
        assert stats["sentiment_distribution"]["利好"] == 2
        assert stats["sentiment_distribution"]["利空"] == 1
        assert stats["avg_confidence"] == 0.7667
        assert stats["avg_elapsed_seconds"] == 1.5

    def test_clear(self, temp_store):
        """测试清空。"""
        temp_store.save(AnalysisResult(event_text="测试"))
        count = temp_store.clear()
        assert count == 1
        assert temp_store.get_stats()["total_results"] == 0
