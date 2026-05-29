"""Embedding 模块单元测试。"""

import numpy as np
import pytest

from knowledge.embedder import EmbedderFactory, EmbedderError, LocalEmbedder


class TestLocalEmbedder:
    """测试本地 Embedding 模型。"""

    @pytest.fixture(scope="module")
    def embedder(self):
        """提供 Embedding 实例（使用轻量模型加速测试）。"""
        try:
            return LocalEmbedder(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )
        except Exception as e:
            pytest.skip(f"无法加载 Embedding 模型: {e}")

    def test_embed_single(self, embedder):
        """测试单条文本向量化。"""
        texts = ["这是一段测试文本"]
        embeddings = embedder.embed(texts)
        assert len(embeddings) == 1
        assert len(embeddings[0]) == embedder.dimension
        assert all(isinstance(x, float) for x in embeddings[0])

    def test_embed_batch(self, embedder):
        """测试批量文本向量化。"""
        texts = ["文本1", "文本2", "文本3"]
        embeddings = embedder.embed(texts)
        assert len(embeddings) == 3
        assert all(len(e) == embedder.dimension for e in embeddings)

    def test_embed_empty(self, embedder):
        """测试空列表返回空。"""
        embeddings = embedder.embed([])
        assert embeddings == []

    def test_embed_query(self, embedder):
        """测试查询向量化。"""
        vector = embedder.embed_query("查询文本")
        assert len(vector) == embedder.dimension
        assert all(isinstance(x, float) for x in vector)

    def test_dimension(self, embedder):
        """测试维度属性。"""
        assert embedder.dimension > 0
        assert isinstance(embedder.dimension, int)

    def test_embedding_consistency(self, embedder):
        """测试相同文本生成相同向量。"""
        text = "一致性测试"
        vec1 = embedder.embed_query(text)
        vec2 = embedder.embed_query(text)
        assert vec1 == vec2


class TestEmbedderFactory:
    """测试 Embedding 工厂。"""

    def test_create_local(self):
        """测试创建本地 embedder。"""
        try:
            embedder = EmbedderFactory.create(
                provider="local",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
            )
            assert isinstance(embedder, LocalEmbedder)
        except Exception as e:
            pytest.skip(f"无法加载模型: {e}")

    def test_create_invalid_provider(self):
        """测试无效提供商抛出异常。"""
        with pytest.raises(EmbedderError, match="不支持"):
            EmbedderFactory.create(provider="invalid")
