"""Embedding 向量化模块。

封装文本 Embedding 模型，支持本地模型和 API 两种模式。
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings
from utils.logger import get_logger

logger = get_logger()


class EmbedderError(Exception):
    """Embedding 异常。"""

    pass


class BaseEmbedder(ABC):
    """Embedding 模型抽象基类。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """将文本列表转换为向量。

        Args:
            texts: 文本列表。

        Returns:
            向量列表，每个向量是 float 列表。
        """
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """将单个查询文本转换为向量。

        Args:
            text: 查询文本。

        Returns:
            向量。
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度。"""
        ...


class LocalEmbedder(BaseEmbedder):
    """本地 Embedding 模型实现。

    使用 sentence-transformers 加载本地模型。
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        """初始化本地 Embedding 模型。

        Args:
            model_name: 模型名称或路径，默认从配置读取。
            device: 运行设备（cpu/cuda），默认从配置读取。
            batch_size: 批处理大小。
        """
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self.batch_size = batch_size

        logger.info(f"正在加载 Embedding 模型: {self.model_name} (device={self.device})")
        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Embedding 模型加载完成，维度: {self.dimension}")
        except Exception as e:
            logger.error(f"Embedding 模型加载失败: {e}")
            raise EmbedderError(f"模型加载失败: {e}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量文本向量化。

        Args:
            texts: 文本列表。

        Returns:
            向量列表。
        """
        if not texts:
            return []

        try:
            embeddings = self._model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"文本向量化失败: {e}")
            raise EmbedderError(f"向量化失败: {e}")

    def embed_query(self, text: str) -> list[float]:
        """查询文本向量化。

        Args:
            text: 查询文本。

        Returns:
            向量。
        """
        result = self.embed([text])
        return result[0] if result else []

    @property
    def dimension(self) -> int:
        """获取向量维度。"""
        return self._model.get_sentence_embedding_dimension()


class APIEmbedder(BaseEmbedder):
    """API Embedding 模型实现。

    通过调用远程 API 获取文本向量（预留接口）。
    """

    def __init__(self, api_key: str, base_url: str, model: str = "text-embedding-ada-002") -> None:
        """初始化 API Embedding。

        Args:
            api_key: API 密钥。
            base_url: API 基础 URL。
            model: 模型名称。
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._dimension = 1536  # 默认 OpenAI ada-002 维度

    def embed(self, texts: list[str]) -> list[list[float]]:
        """通过 API 批量向量化（预留实现）。"""
        raise NotImplementedError("API Embedder 尚未实现，请使用 LocalEmbedder")

    def embed_query(self, text: str) -> list[float]:
        """通过 API 单条向量化（预留实现）。"""
        raise NotImplementedError("API Embedder 尚未实现，请使用 LocalEmbedder")

    @property
    def dimension(self) -> int:
        """向量维度。"""
        return self._dimension


class EmbedderFactory:
    """Embedding 模型工厂。

    根据配置创建对应的 Embedder 实例。
    """

    @staticmethod
    def create(
        provider: str = "local",
        model_name: str | None = None,
        device: str | None = None,
    ) -> BaseEmbedder:
        """创建 Embedding 模型实例。

        Args:
            provider: 提供商类型，目前仅支持 "local"。
            model_name: 模型名称，默认从配置读取。
            device: 运行设备，默认从配置读取。

        Returns:
            Embedder 实例。
        """
        if provider == "local":
            return LocalEmbedder(model_name=model_name, device=device)
        else:
            raise EmbedderError(f"不支持的 Embedding 提供商: {provider}")
