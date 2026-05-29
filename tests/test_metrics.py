"""监控指标模块单元测试。"""

import time

import pytest

from utils.metrics import (
    MetricsCollector,
    record_cache_hit,
    record_cache_miss,
    record_llm_call,
    record_vector_search,
)


class TestMetricsCollector:
    """测试指标收集器。"""

    @pytest.fixture
    def collector(self):
        """提供干净的收集器。"""
        c = MetricsCollector()
        yield c
        c.reset()

    def test_counter(self, collector):
        """测试计数器。"""
        collector.counter("requests", 1)
        collector.counter("requests", 2)
        data = collector.get_all()
        assert data["counters"]["requests"] == 3

    def test_counter_with_labels(self, collector):
        """测试带标签的计数器。"""
        collector.counter("requests", 1, {"method": "GET"})
        collector.counter("requests", 1, {"method": "POST"})
        data = collector.get_all()
        assert len(data["counters"]) == 2

    def test_gauge(self, collector):
        """测试仪表盘。"""
        collector.gauge("temperature", 36.5)
        collector.gauge("temperature", 37.0)
        data = collector.get_all()
        assert data["gauges"]["temperature"] == 37.0

    def test_gauge_delta(self, collector):
        """测试仪表盘增量。"""
        collector.gauge("connections", 10)
        collector.gauge_delta("connections", 5)
        data = collector.get_all()
        assert data["gauges"]["connections"] == 15

    def test_histogram(self, collector):
        """测试直方图。"""
        for v in [1, 2, 3, 4, 5]:
            collector.histogram("latency", v)
        data = collector.get_all()
        hist = data["histograms"]["latency"]
        assert hist["count"] == 5
        assert hist["min"] == 1
        assert hist["max"] == 5
        assert hist["avg"] == 3

    def test_histogram_percentile(self, collector):
        """测试百分位数。"""
        for v in range(1, 101):
            collector.histogram("latency", v)
        data = collector.get_all()
        hist = data["histograms"]["latency"]
        assert 49 <= hist["p50"] <= 51
        assert 94 <= hist["p95"] <= 96
        assert 98 <= hist["p99"] <= 100

    def test_timer_context(self, collector):
        """测试计时器上下文。"""
        with collector.timer("operation"):
            time.sleep(0.01)
        data = collector.get_all()
        assert "operation" in data["histograms"]
        assert data["histograms"]["operation"]["count"] == 1

    def test_prometheus_export(self, collector):
        """测试 Prometheus 格式导出。"""
        collector.counter("requests", 5, {"status": "200"})
        collector.gauge("active_users", 100)
        output = collector.export_prometheus()
        assert "requests" in output
        assert "active_users" in output
        assert "TYPE" in output

    def test_reset(self, collector):
        """测试重置。"""
        collector.counter("test", 1)
        collector.reset()
        data = collector.get_all()
        assert len(data["counters"]) == 0


class TestRecordHelpers:
    """测试便捷记录函数。"""

    def test_record_llm_call(self):
        """测试记录 LLM 调用。"""
        from utils.metrics import metrics
        metrics.reset()
        record_llm_call("kimi", 1.5, True, tokens_in=100, tokens_out=50)
        data = metrics.get_all()
        assert data["counters"]["llm_calls_total{model=\"kimi\"}"] == 1
        assert any("llm_call_duration_seconds" in k for k in data["histograms"])

    def test_record_cache(self):
        """测试记录缓存。"""
        from utils.metrics import metrics
        metrics.reset()
        record_cache_hit("embedder")
        record_cache_miss("embedder")
        data = metrics.get_all()
        assert data["counters"]["cache_hits_total{cache=\"embedder\"}"] == 1
        assert data["counters"]["cache_misses_total{cache=\"embedder\"}"] == 1

    def test_record_vector_search(self):
        """测试记录向量检索。"""
        from utils.metrics import metrics
        metrics.reset()
        record_vector_search(0.5, 10)
        data = metrics.get_all()
        assert "vector_search_duration_seconds" in data["histograms"]
        assert data["gauges"]["vector_search_results"] == 10
