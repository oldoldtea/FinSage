"""pytest 全局配置和 fixtures。"""

import hashlib
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class MockEmbedder:
    """轻量 mock embedder，用于加速测试，避免加载真实模型。"""

    def __init__(self, dimension: int = 384):
        self._dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        """基于文本内容哈希生成确定性向量。"""
        return [self._hash_to_vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """基于文本内容哈希生成确定性向量。"""
        return self._hash_to_vec(text)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _hash_to_vec(self, text: str) -> list[float]:
        """使用 MD5 哈希生成确定性浮点向量。"""
        h = hashlib.md5(text.encode("utf-8")).digest()
        floats = []
        for i in range(self._dimension):
            byte_val = h[i % len(h)]
            floats.append((byte_val / 255.0) * 2 - 1)
        return floats


def pytest_configure(config):
    """在测试收集前 mock 重型依赖，避免加载真实模型。"""
    import numpy as np
    # Mock sentence_transformers
    mock_st_module = MagicMock()
    mock_st = MagicMock()
    def _mock_encode(texts, **kwargs):
        dim = 384
        if isinstance(texts, str):
            texts = [texts]
        return np.array([[0.1] * dim for _ in texts])
    mock_st.encode = _mock_encode
    mock_st.get_sentence_embedding_dimension.return_value = 384
    mock_st_module.SentenceTransformer = MagicMock(return_value=mock_st)
    sys.modules.setdefault("sentence_transformers", mock_st_module)


def pytest_unconfigure(config):
    """清理 mock。"""
    sys.modules.pop("sentence_transformers", None)


@pytest.fixture(scope="session", autouse=True)
def mock_embedder_factory():
    """全局 patch EmbedderFactory.create，使测试无需加载真实模型。"""
    from unittest.mock import patch

    def _create_mock(*args, **kwargs):
        provider = kwargs.get("provider", "local")
        if args:
            provider = args[0]
        if provider not in ("local", "api"):
            from knowledge.embedder import EmbedderError
            raise EmbedderError(f"不支持的 Embedding 提供商: {provider}")
        return MockEmbedder()

    patches = [
        patch("knowledge.embedder.EmbedderFactory.create", staticmethod(_create_mock)),
        patch("knowledge.vector_store.EmbedderFactory.create", staticmethod(_create_mock)),
        patch("knowledge.embedder_cache.EmbedderFactory.create", staticmethod(_create_mock)),
        patch("knowledge.embedder_service.EmbedderFactory.create", staticmethod(_create_mock)),
        patch("knowledge.indexer.EmbedderFactory.create", staticmethod(_create_mock)),
    ]
    for p in patches:
        p.start()
    yield
    for p in patches:
        p.stop()


@pytest.fixture(autouse=True)
def clear_caches():
    """每个测试前清理结果缓存和LLM缓存，以及临时数据目录。"""
    import shutil
    from pathlib import Path

    from config import settings
    from core.agent import ResultCache
    from core.llm_provider import LLMCache

    ResultCache().clear()
    LLMCache().clear()
    yield
    # 测试后清理 data/ 目录下的临时 .db 文件（保留 chroma_db）
    data_dir = settings.data_dir
    if data_dir.exists():
        for f in data_dir.glob("*.db"):
            try:
                f.unlink()
            except Exception:
                pass
        # 清理 embeddings 子目录
        embed_dir = data_dir / "embeddings"
        if embed_dir.exists():
            try:
                shutil.rmtree(embed_dir)
            except Exception:
                pass
