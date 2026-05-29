"""VectorStore 批量优化单元测试。"""

import tempfile
from unittest.mock import MagicMock

import numpy as np
import pytest

from knowledge.vector_store import VectorStore, VectorStoreError


class TestVectorStoreBatch:
    """测试 VectorStore 批量写入和流式编码。"""

    @pytest.fixture
    def mock_embedder(self):
        """创建模拟 Embedder。"""
        embedder = MagicMock()
        embedder.dimension = 3
        embedder.embed.return_value = [[0.1, 0.2, 0.3]]
        embedder.embed_query.return_value = [0.1, 0.2, 0.3]
        return embedder

    @pytest.fixture
    def temp_vector_store(self, mock_embedder):
        """提供临时 VectorStore。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(
                db_path=f"{tmpdir}/test_chroma",
                collection_name="test_collection",
                embedder=mock_embedder,
                batch_size=3,
                embed_chunk_size=2,
            )
            yield store

    def test_add_documents_small_batch(self, temp_vector_store, mock_embedder):
        """测试小批量直接写入。"""
        docs = ["文档1", "文档2"]
        mock_embedder.embed.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

        ids = temp_vector_store.add_documents(docs)
        assert len(ids) == 2
        # 小批量应一次调用 embed
        mock_embedder.embed.assert_called_once()

    def test_add_documents_large_batch(self, temp_vector_store, mock_embedder):
        """测试大批量分批写入。"""
        docs = [f"文档{i}" for i in range(10)]
        mock_embedder.embed.return_value = [[float(i), float(i + 1), float(i + 2)] for i in range(10)]

        ids = temp_vector_store.add_documents(docs)
        assert len(ids) == 10

    def test_stream_embed_chunks(self, temp_vector_store, mock_embedder):
        """测试流式编码分 chunk。"""
        docs = [f"文档{i}" for i in range(5)]
        # embed_chunk_size=2，应分 3 次调用
        mock_embedder.embed.side_effect = [
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]],
            [[1.3, 1.4, 1.5]],
        ]

        ids = temp_vector_store.add_documents(docs)
        assert len(ids) == 5
        assert mock_embedder.embed.call_count == 3

    def test_quota_check(self, mock_embedder):
        """测试存储配额检查。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(
                db_path=f"{tmpdir}/quota_chroma",
                collection_name="quota_collection",
                embedder=mock_embedder,
                doc_quota=2,
            )

            # 先添加 2 条
            mock_embedder.embed.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
            store.add_documents(["文档1", "文档2"])

            # 再添加应触发配额超限
            mock_embedder.embed.return_value = [[0.7, 0.8, 0.9]]
            with pytest.raises(VectorStoreError, match="配额"):
                store.add_documents(["文档3"])

    def test_empty_documents(self, temp_vector_store):
        """测试空文档列表。"""
        ids = temp_vector_store.add_documents([])
        assert ids == []

    def test_delete_batch(self, temp_vector_store, mock_embedder):
        """测试批量删除。"""
        docs = [f"文档{i}" for i in range(5)]
        mock_embedder.embed.return_value = [[float(i), float(i + 1), float(i + 2)] for i in range(5)]

        ids = temp_vector_store.add_documents(docs)
        assert len(ids) == 5

        # 删除不应报错
        temp_vector_store.delete(ids)

    def test_stats(self, temp_vector_store, mock_embedder):
        """测试统计信息。"""
        docs = ["文档1", "文档2"]
        mock_embedder.embed.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

        temp_vector_store.add_documents(docs)
        stats = temp_vector_store.get_collection_stats()

        assert stats["collection_name"] == "test_collection"
        assert stats["document_count"] == 2
        assert stats["batch_size"] == 3
        assert stats["quota_usage"] == 0  # 无配额限制

    def test_update_batch(self, temp_vector_store, mock_embedder):
        """测试批量更新。"""
        # 使用 batch_size=3, embed_chunk_size=2
        # 需要 4 条文档才能触发分批写入
        docs = ["文档1", "文档2", "文档3", "文档4"]
        mock_embedder.embed.return_value = [
            [0.1, 0.2, 0.3], [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9], [1.0, 1.1, 1.2],
        ]

        ids = temp_vector_store.add_documents(docs)
        assert len(ids) == 4

        # 更新
        new_docs = ["新文档1", "新文档2", "新文档3", "新文档4"]
        mock_embedder.embed.return_value = [
            [2.0, 3.0, 4.0], [5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0], [11.0, 12.0, 13.0],
        ]
        temp_vector_store.update(ids, new_docs)

        # 验证更新后内容
        results = temp_vector_store.search("新文档")
        assert len(results) > 0
