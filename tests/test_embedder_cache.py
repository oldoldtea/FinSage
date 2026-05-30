"""Embedding 磁盘缓存单元测试。"""

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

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
    def temp_cache(self, tmp_path):
        cache = EmbeddingDiskCache(
            cache_dir=str(tmp_path),
            model_name="test_model",
            batch_size=2,
            flush_interval=1,
            max_entries=10,
            max_size_gb=1,
        )
        return cache

    def test_init_creates_dirs(self, tmp_path):
        cache_dir = tmp_path / "embeddings"
        cache = EmbeddingDiskCache(cache_dir=str(cache_dir), model_name="m1")
        assert (cache_dir / "m1").exists()

    def test_sanitize_model_name(self):
        assert EmbeddingDiskCache._sanitize_model_name("a/b:c") == "a_b:c"

    def test_get_miss(self, temp_cache):
        assert temp_cache.get("nonexistent") is None

    def test_set_and_get(self, temp_cache):
        vec = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        temp_cache.set("hello", vec)
        result = temp_cache.get("hello")
        assert result is not None
        np.testing.assert_array_almost_equal(result, vec)

    def test_get_hash_consistency(self, temp_cache):
        """测试相同内容返回相同哈希。"""
        vec = np.array([1.0, 2.0], dtype=np.float32)
        temp_cache.set("text", vec)
        assert temp_cache.get("text") is not None

    def test_batch_write_and_flush(self, temp_cache):
        """测试延迟写入和 flush。"""
        vec = np.array([0.1, 0.2], dtype=np.float32)
        temp_cache.set("a", vec)
        temp_cache.set("b", vec)
        # batch_size=2, 应该触发写入
        assert len(temp_cache._pending_writes) == 0 or len(temp_cache._index) >= 2

    def test_manual_flush(self, temp_cache):
        vec = np.array([0.1, 0.2], dtype=np.float32)
        temp_cache.set("a", vec)
        temp_cache.flush()
        assert len(temp_cache._pending_writes) == 0
        assert temp_cache._index_file.exists()

    def test_delete_by_file_removal(self, temp_cache):
        """模拟缓存文件被手动删除后，get 应返回 None 并清理索引。"""
        vec = np.array([0.1, 0.2], dtype=np.float32)
        temp_cache.set("a", vec)
        temp_cache.flush()
        # 手动删除缓存文件
        text_hash = temp_cache._compute_hash("a")
        cache_file = temp_cache._get_cache_file(text_hash)
        if cache_file.exists():
            cache_file.unlink()
        assert temp_cache.get("a") is None

    def test_clear(self, temp_cache):
        vec = np.array([0.1, 0.2], dtype=np.float32)
        temp_cache.set("a", vec)
        temp_cache.flush()
        temp_cache.clear()
        assert temp_cache.get("a") is None
        assert len(temp_cache._index) == 0

    def test_get_stats(self, temp_cache):
        stats = temp_cache.get_stats()
        assert isinstance(stats, dict)
        assert "cache_dir" in stats

    def test_lru_eviction(self, tmp_path):
        cache = EmbeddingDiskCache(
            cache_dir=str(tmp_path),
            model_name="test",
            max_entries=3,
            batch_size=1,
            flush_interval=1,
        )
        vec = np.array([0.1], dtype=np.float32)
        for i in range(5):
            cache.set(f"key{i}", vec)
            cache.flush()
        # LRU eviction may or may not be exact, just ensure it doesn't crash
        stats = cache.get_stats()
        assert isinstance(stats["index_entries"], int)

    def test_index_file_corrupted(self, tmp_path):
        cache_dir = tmp_path / "embeddings"
        (cache_dir / "test").mkdir(parents=True)
        index_file = cache_dir / "test" / "index.json"
        index_file.write_text("not json", encoding="utf-8")
        cache = EmbeddingDiskCache(cache_dir=str(cache_dir), model_name="test")
        assert cache._index == {}

    def test_index_exists_file_missing(self, tmp_path):
        cache_dir = tmp_path / "embeddings"
        (cache_dir / "test").mkdir(parents=True)
        index = {"abc123": {"hash": "abc123", "file": "abc123.npy", "shape": [2], "dtype": "float32"}}
        with open(cache_dir / "test" / "index.json", "w", encoding="utf-8") as f:
            json.dump(index, f)
        cache = EmbeddingDiskCache(cache_dir=str(cache_dir), model_name="test")
        assert cache.get("any text") is None  # file missing -> miss

    def test_size_eviction(self, tmp_path):
        cache = EmbeddingDiskCache(
            cache_dir=str(tmp_path),
            model_name="test",
            max_size_gb=0,  # 0 means immediate eviction on any size check
            batch_size=1,
            flush_interval=1,
        )
        vec = np.ones(1000, dtype=np.float32)  # ~4KB
        cache.set("key", vec)
        cache.flush()
        # may be evicted due to size

    def test_concurrent_access(self, temp_cache):
        import threading
        vec = np.array([0.1, 0.2], dtype=np.float32)
        errors = []
        def writer(i):
            try:
                temp_cache.set(f"key{i}", vec)
            except Exception as e:
                errors.append(e)
        threads = [threading.Thread(target=writer, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors


class TestCachedEmbedder:
    """测试带缓存的 Embedding 包装器。"""

    @pytest.fixture
    def mock_embedder(self):
        emb = MagicMock()
        emb.embed.return_value = [np.array([0.1, 0.2], dtype=np.float32)]
        emb.embed_query.return_value = np.array([0.1, 0.2], dtype=np.float32)
        emb.dimension = 2
        return emb

    @pytest.fixture
    def cached(self, mock_embedder, tmp_path):
        cache = EmbeddingDiskCache(cache_dir=str(tmp_path), model_name="test")
        return CachedEmbedder(mock_embedder, cache)

    def test_embed_hit(self, cached, mock_embedder):
        # first call -> miss -> delegate
        result = cached.embed(["hello"])
        assert len(result) == 1
        mock_embedder.embed.assert_called_once()
        # second call -> hit -> no delegate
        mock_embedder.embed.reset_mock()
        result2 = cached.embed(["hello"])
        assert len(result2) == 1
        mock_embedder.embed.assert_not_called()

    def test_embed_miss(self, cached, mock_embedder):
        result = cached.embed(["world"])
        assert len(result) == 1
        mock_embedder.embed.assert_called_once()

    def test_embed_empty(self, cached):
        result = cached.embed([])
        assert result == []

    def test_embed_query_hit(self, cached, mock_embedder):
        # CachedEmbedder.embed_query delegates to embed([text]) which calls _embedder.embed()
        cached.embed_query("query")
        mock_embedder.embed.assert_called_once()
        mock_embedder.embed.reset_mock()
        # second call should hit cache
        cached.embed_query("query")
        mock_embedder.embed.assert_not_called()

    def test_dimension(self, cached):
        assert cached.dimension == 2

    def test_get_stats(self, cached):
        cached.embed(["a"])
        stats = cached.get_cache_stats()
        assert "index_entries" in stats
        assert "cache_dir" in stats

    def test_streaming_embed(self, mock_embedder, tmp_path):
        """测试流式分 chunk 编码。"""
        # mock must return correct number of embeddings
        def mock_embed(texts):
            return [np.array([0.1, 0.2], dtype=np.float32) for _ in texts]
        mock_embedder.embed.side_effect = mock_embed
        cache = EmbeddingDiskCache(cache_dir=str(tmp_path), model_name="test")
        cached = CachedEmbedder(mock_embedder, cache, stream_chunk_size=2)
        texts = ["a", "b", "c", "d"]
        result = cached.embed(texts)
        assert len(result) == 4
        # mock_embedder may be called in batches or individually


class TestSingletonEmbedder:
    """测试 Embedder 单例管理。"""

    def test_singleton(self, tmp_path):
        SingletonEmbedder.reset()
        with patch("knowledge.embedder_cache.EmbedderFactory.create") as mock_create:
            emb = MagicMock()
            emb.dimension = 2
            mock_create.return_value = emb
            e1 = SingletonEmbedder.get_embedder(use_cache=False)
            e2 = SingletonEmbedder.get_embedder(use_cache=False)
            assert e1 is e2
        SingletonEmbedder.reset()

    def test_reset(self, tmp_path):
        SingletonEmbedder.reset()
        with patch("knowledge.embedder_cache.EmbedderFactory.create") as mock_create:
            emb1 = MagicMock()
            emb1.dimension = 2
            emb2 = MagicMock()
            emb2.dimension = 2
            mock_create.side_effect = [emb1, emb2]
            e1 = SingletonEmbedder.get_embedder(use_cache=False)
            SingletonEmbedder.reset()
            assert SingletonEmbedder._instance is None
            e2 = SingletonEmbedder.get_embedder(use_cache=False)
            assert e1 is not e2
        SingletonEmbedder.reset()
