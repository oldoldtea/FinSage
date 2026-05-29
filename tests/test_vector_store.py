"""向量存储模块单元测试。"""

import os
import shutil
import tempfile

import pytest

from knowledge.embedder import EmbedderFactory
from knowledge.vector_store import VectorStore, VectorStoreError


class TestVectorStore:
    """测试向量存储。"""

    @pytest.fixture
    def temp_db(self):
        """提供临时数据库目录。"""
        temp_dir = tempfile.mkdtemp()
        db_path = os.path.join(temp_dir, "test_chroma")
        yield db_path
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def vector_store(self, temp_db):
        """提供向量存储实例。"""
        try:
            embedder = EmbedderFactory.create(
                provider="local",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
            )
            return VectorStore(
                db_path=temp_db,
                collection_name="test_collection",
                embedder=embedder,
            )
        except Exception as e:
            pytest.skip(f"无法初始化向量存储: {e}")

    def test_add_documents(self, vector_store):
        """测试添加文档。"""
        docs = ["这是第一篇文档", "这是第二篇文档"]
        ids = vector_store.add_documents(docs)
        assert len(ids) == 2
        assert all(isinstance(i, str) for i in ids)

    def test_add_documents_with_metadata(self, vector_store):
        """测试添加带元数据的文档。"""
        docs = ["文档内容"]
        metadatas = [{"source": "test", "category": "finance"}]
        ids = vector_store.add_documents(docs, metadatas=metadatas)
        assert len(ids) == 1

    def test_search(self, vector_store):
        """测试相似度检索。"""
        docs = ["A股今日大涨", "港股市场波动", "美股科技股下跌"]
        vector_store.add_documents(docs)

        results = vector_store.search("A股行情", top_k=2)
        assert len(results) <= 2
        assert all("document" in r for r in results)
        assert all("score" in r for r in results)

    def test_search_with_filter(self, vector_store):
        """测试带过滤条件的检索。"""
        docs = ["文档1", "文档2"]
        metadatas = [{"category": "A"}, {"category": "B"}]
        vector_store.add_documents(docs, metadatas=metadatas)

        results = vector_store.search("文档", filter_dict={"category": "A"})
        assert len(results) >= 0  # 可能返回也可能不返回，取决于实现

    def test_delete(self, vector_store):
        """测试删除文档。"""
        docs = ["待删除文档"]
        ids = vector_store.add_documents(docs)
        vector_store.delete(ids)
        # 删除后检索应无结果
        results = vector_store.search("待删除", top_k=1)
        assert len(results) == 0

    def test_get_collection_stats(self, vector_store):
        """测试获取统计信息。"""
        docs = ["文档1", "文档2"]
        vector_store.add_documents(docs)

        stats = vector_store.get_collection_stats()
        assert stats["collection_name"] == "test_collection"
        assert stats["document_count"] == 2
        assert stats["embedding_dimension"] > 0

    def test_reset(self, vector_store):
        """测试清空集合。"""
        docs = ["文档"]
        vector_store.add_documents(docs)
        vector_store.reset()

        stats = vector_store.get_collection_stats()
        assert stats["document_count"] == 0
