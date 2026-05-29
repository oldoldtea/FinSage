"""DataCollector 缓存模块单元测试。"""

import tempfile
import time

import pytest

from data.collector_cache import DataCache, DataCacheError


class TestDataCache:
    """测试数据采集本地缓存。"""

    @pytest.fixture
    def temp_cache(self):
        """提供临时缓存实例。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = DataCache(
                cache_db_path=f"{tmpdir}/test_cache.db",
                default_ttl=2,
                max_entries=100,
            )
            yield cache
            cache.clear()

    def test_set_and_get(self, temp_cache):
        """测试基本写入和读取。"""
        data = {"price": 100.5, "volume": 10000}
        temp_cache.set("akshare", "get_realtime_quote", {"stock_code": "600519"}, data)

        result = temp_cache.get("akshare", "get_realtime_quote", {"stock_code": "600519"})
        assert result == data

    def test_get_miss(self, temp_cache):
        """测试缓存未命中。"""
        result = temp_cache.get("akshare", "unknown_method", {})
        assert result is None

    def test_ttl_expiration(self, temp_cache):
        """测试 TTL 过期。"""
        data = {"price": 100.5}
        temp_cache.set("akshare", "get_news", {"limit": 10}, data, ttl=1)

        # 立即读取应命中
        result = temp_cache.get("akshare", "get_news", {"limit": 10})
        assert result == data

        # 等待过期
        time.sleep(2)
        result = temp_cache.get("akshare", "get_news", {"limit": 10})
        assert result is None

    def test_different_params(self, temp_cache):
        """测试不同参数生成不同缓存键。"""
        data1 = {"price": 100.0}
        data2 = {"price": 200.0}

        temp_cache.set("akshare", "get_quote", {"code": "600519"}, data1)
        temp_cache.set("akshare", "get_quote", {"code": "000001"}, data2)

        result1 = temp_cache.get("akshare", "get_quote", {"code": "600519"})
        result2 = temp_cache.get("akshare", "get_quote", {"code": "000001"})

        assert result1 == data1
        assert result2 == data2

    def test_clear(self, temp_cache):
        """测试清空缓存。"""
        temp_cache.set("akshare", "method1", {}, {"a": 1})
        temp_cache.set("tushare", "method2", {}, {"b": 2})

        count = temp_cache.clear()
        assert count == 2

        assert temp_cache.get("akshare", "method1", {}) is None
        assert temp_cache.get("tushare", "method2", {}) is None

    def test_clear_source(self, temp_cache):
        """测试按数据源清空。"""
        temp_cache.set("akshare", "method1", {}, {"a": 1})
        temp_cache.set("tushare", "method2", {}, {"b": 2})

        count = temp_cache.clear_source("akshare")
        assert count == 1

        assert temp_cache.get("akshare", "method1", {}) is None
        assert temp_cache.get("tushare", "method2", {}) == {"b": 2}

    def test_stats(self, temp_cache):
        """测试统计信息。"""
        temp_cache.set("akshare", "method1", {}, {"a": 1})
        temp_cache.set("akshare", "method2", {}, {"b": 2})
        temp_cache.set("tushare", "method3", {}, {"c": 3})

        stats = temp_cache.get_stats()
        assert stats["total_entries"] == 3
        assert stats["sources"]["akshare"] == 2
        assert stats["sources"]["tushare"] == 1

    def test_max_entries_cleanup(self, temp_cache):
        """测试超出最大条目数自动清理。"""
        cache = DataCache(
            cache_db_path=temp_cache._db_path,
            default_ttl=3600,
            max_entries=5,
        )

        # 写入 10 条数据
        for i in range(10):
            cache.set("akshare", f"method{i}", {}, {"index": i})

        stats = cache.get_stats()
        # 应被清理到 80% 以下
        assert stats["total_entries"] <= 4

    def test_complex_data_types(self, temp_cache):
        """测试复杂数据类型缓存。"""
        data = {
            "list": [1, 2, 3],
            "nested": {"a": {"b": "c"}},
            "null": None,
            "bool": True,
        }
        temp_cache.set("akshare", "complex", {}, data)

        result = temp_cache.get("akshare", "complex", {})
        assert result == data
