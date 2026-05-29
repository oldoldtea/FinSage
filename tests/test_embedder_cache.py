"""Embedding 缓存模块单元测试。"""

import os
import tempfile
import time

import numpy as np
import pytest

from knowledge.embedder_cache import (
    CachedEmbedder,
    EmbeddingDiskCache,
    EmbedderCacheError,
    SingletonEmbedder,
)


class TestEmbeddingDiskCache:
    """测试 Embedding 磁盘缓存。"""

    @pytest.fixture
    def temp_cache(self):
        """提供临时缓存目录。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = EmbeddingDiskCache(
                cache_dir=tmpdir,
                model_name="test_model",
                batch_size=3,
                flush_interval=1,
                max_entries=10,
            )
            yield cache
            cache.clear()

    def test_set_and_get(self, temp_cache):
        """测试基本写入和读取。"""
        text = "这是一段测试文本"
        vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        temp_cache.set(text, vector)
        temp_cache.flush()

        result = temp_cache.get(text)
        assert result is not None
        np.testing.assert_array_equal(result, vector)

    def test_get_miss(self, temp_cache):
        """测试缓存未命中。"""
        result = temp_cache.get("不存在的文本")
        assert result is None

    def test_batch_operations(self, temp_cache):
        """测试批量操作。"""
        texts = ["文本1", "文本2", "文本3"]
        vectors = [
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.3, 0.4], dtype=np.float32),
            np.array([0.5, 0.6], dtype=np.float32),
        ]

        temp_cache.set_batch(texts, vectors)
        temp_cache.flush()

        results, miss_indices = temp_cache.get_batch(texts)
        assert len(miss_indices) == 0
        for i, vec in enumerate(results):
            np.testing.assert_array_equal(vec, vectors[i])

    def test_content_hash_consistency(self, temp_cache):
        """测试相同内容产生相同哈希。"""
        text = "一致性测试文本"
        vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        temp_cache.set(text, vector)
        temp_cache.flush()

        # 再次获取应命中
        result = temp_cache.get(text)
        assert result is not None
        np.testing.assert_array_equal(result, vector)

    def test_clear(self, temp_cache):
        """测试清空缓存。"""
        texts = ["文本A", "文本B"]
        vectors = [
            np.array([0.1], dtype=np.float32),
            np.array([0.2], dtype=np.float32),
        ]

        temp_cache.set_batch(texts, vectors)
        temp_cache.flush()

        count = temp_cache.clear()
        assert count == 2

        for text in texts:
            assert temp_cache.get(text) is None

    def test_stats(self, temp_cache):
        """测试缓存统计。"""
        stats_before = temp_cache.get_stats()
        assert stats_before["total_files"] == 0

        temp_cache.set("测试", np.array([0.1], dtype=np.float32))
        temp_cache.flush()

        stats_after = temp_cache.get_stats()
        assert stats_after["total_files"] == 1
        assert stats_after["index_entries"] == 1

    def test_lru_eviction(self, temp_cache):
        """测试 LRU 淘汰。"""
        # 写入超过 max_entries 的数据
        for i in range(15):
            temp_cache.set(f"文本{i}", np.array([float(i)], dtype=np.float32))

        temp_cache.flush()

        stats = temp_cache.get_stats()
        # 应该被淘汰到 80% 以下 (max_entries=10, target=8)
        # 允许边界情况，因为淘汰是在写入时触发的
        assert stats["index_entries"] <= 10

    def test_flush_delay(self, temp_cache):
        """测试延迟写入。"""
        temp_cache.set("延迟测试", np.array([0.1], dtype=np.float32))

        # 未 flush 前，index 中应有 pending_writes
        assert len(temp_cache._pending_writes) == 1

        temp_cache.flush()
        assert len(temp_cache._pending_writes) == 0

    def test_file_not_exists_after_index(self, temp_cache):
        """测试索引存在但文件丢失的情况。"""
        text = "文件丢失测试"
        vector = np.array([0.1], dtype=np.float32)

        temp_cache.set(text, vector)
        temp_cache.flush()

        # 手动删除文件
        cache_file = temp_cache._get_cache_file(temp_cache._compute_hash(text))
        if cache_file.exists():
            cache_file.unlink()

        # 再次获取应返回 None
        result = temp_cache.get(text)
        assert result is None


class TestCachedEmbedder:
    """测试带缓存的 Embedder 包装器。"""

    @pytest.fixture
    def mock_embedder(self):
        """创建模拟 Embedder。"""

        class MockEmbedder:
            def __init__(self):
                self.model_name = "mock"
                self.dimension = 3
                self.call_count = 0

            def embed(self, texts):
                self.call_count += 1
                return [[float(i), float(i + 1), float(i + 2)] for i in range(len(texts))]

            def embed_query(self, text):
                return [0.0, 1.0, 2.0]

        return MockEmbedder()

    @pytest.fixture
    def temp_cached_embedder(self, mock_embedder):
        """提供临时 CachedEmbedder。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = EmbeddingDiskCache(
                cache_dir=tmpdir,
                model_name="mock",
                batch_size=2,
                flush_interval=1,
            )
            embedder = CachedEmbedder(
                embedder=mock_embedder,
                cache=cache,
                stream_chunk_size=3,
            )
            yield embedder, mock_embedder
            cache.clear()

    def test_embed_with_cache(self, temp_cached_embedder):
        """测试带缓存的向量化。"""
        embedder, mock = temp_cached_embedder

        texts = ["文本1", "文本2"]
        result1 = embedder.embed(texts)
        assert len(result1) == 2
        assert mock.call_count == 1

        # 再次编码相同文本，应命中缓存
        result2 = embedder.embed(texts)
        assert len(result2) == 2
        # mock 不应被再次调用
        assert mock.call_count == 1

    def test_embed_query(self, temp_cached_embedder):
        """测试查询向量化。"""
        embedder, _ = temp_cached_embedder

        result = embedder.embed_query("查询文本")
        assert len(result) == 3
        assert all(isinstance(x, float) for x in result)

    def test_stream_processing(self, temp_cached_embedder):
        """测试流式分 chunk 处理。"""
        embedder, mock = temp_cached_embedder

        # stream_chunk_size=3，5 条文本应分 2 个 chunk
        texts = ["文本1", "文本2", "文本3", "文本4", "文本5"]
        result = embedder.embed(texts)

        assert len(result) == 5
        # 第一次调用 2 个 chunk
        assert mock.call_count == 2

        # 再次调用应全部命中缓存
        result2 = embedder.embed(texts)
        assert len(result2) == 5
        assert mock.call_count == 2

    def test_empty_list(self, temp_cached_embedder):
        """测试空列表返回空。"""
        embedder, _ = temp_cached_embedder

        result = embedder.embed([])
        assert result == []

    def test_cache_stats(self, temp_cached_embedder):
        """测试缓存统计。"""
        embedder, _ = temp_cached_embedder

        embedder.embed(["测试1", "测试2"])
        embedder.flush_cache()

        stats = embedder.get_cache_stats()
        assert stats["index_entries"] == 2
        assert stats["total_files"] == 2


class TestSingletonEmbedder:
    """测试 Embedder 单例管理器。"""

    def setup_method(self):
        """每个测试前重置单例。"""
        SingletonEmbedder.reset()

    def teardown_method(self):
        """每个测试后重置单例。"""
        SingletonEmbedder.reset()

    def test_singleton_returns_same_instance(self):
        """测试单例返回相同实例。"""
        # 使用 mock 避免加载真实模型
        from knowledge.embedder import BaseEmbedder

        class MockBaseEmbedder(BaseEmbedder):
            def __init__(self):
                self.model_name = "mock_singleton"

            @property
            def dimension(self):
                return 3

            def embed(self, texts):
                return [[0.0, 1.0, 2.0]] * len(texts)

            def embed_query(self, text):
                return [0.0, 1.0, 2.0]

        # 注入 mock
        SingletonEmbedder._instance = MockBaseEmbedder()

        instance1 = SingletonEmbedder.get_embedder(use_cache=False)
        instance2 = SingletonEmbedder.get_embedder(use_cache=False)

        assert instance1 is instance2

    def test_reset_clears_instances(self):
        """测试重置清除实例。"""
        from knowledge.embedder import BaseEmbedder

        class MockBaseEmbedder(BaseEmbedder):
            def __init__(self):
                self.model_name = "mock_reset"

            @property
            def dimension(self):
                return 3

            def embed(self, texts):
                return [[0.0, 1.0, 2.0]] * len(texts)

            def embed_query(self, text):
                return [0.0, 1.0, 2.0]

        SingletonEmbedder._instance = MockBaseEmbedder()
        instance1 = SingletonEmbedder.get_embedder(use_cache=False)

        SingletonEmbedder.reset()
        assert SingletonEmbedder._instance is None
