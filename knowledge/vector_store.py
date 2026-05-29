"""向量数据库接口封装模块。

基于 ChromaDB 实现金融知识的向量化存储与相似度检索。
优化特性：
- 批量写入支持（自动分批，避免大事务）
- 流式编码（大列表分 chunk，避免 OOM）
- 存储配额检查和预警
- 连接复用
"""

import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from config import settings
from knowledge.embedder import BaseEmbedder, EmbedderFactory
from utils.logger import get_logger

logger = get_logger()


class VectorStoreError(Exception):
    """向量数据库异常。"""

    pass


class VectorStore:
    """ChromaDB 向量存储封装。

    提供文档的增删改查和相似度检索功能。
    支持批量写入、流式编码和存储配额管理。
    """

    # 默认批量写入大小
    DEFAULT_BATCH_SIZE = 1000
    # 默认流式编码 chunk 大小
    DEFAULT_EMBED_CHUNK_SIZE = 500
    # 默认存储配额（文档数），0 表示无限制
    DEFAULT_DOC_QUOTA = 0

    def __init__(
        self,
        db_path: str | None = None,
        collection_name: str | None = None,
        embedder: BaseEmbedder | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        embed_chunk_size: int = DEFAULT_EMBED_CHUNK_SIZE,
        doc_quota: int = DEFAULT_DOC_QUOTA,
    ) -> None:
        """初始化向量存储。

        Args:
            db_path: 数据库持久化路径，默认从配置读取。
            collection_name: 集合名称，默认从配置读取。
            embedder: Embedding 模型实例，为 None 时自动创建。
            batch_size: 批量写入大小。
            embed_chunk_size: 流式编码 chunk 大小。
            doc_quota: 文档数量配额，0 表示无限制。
        """
        self.db_path = db_path or settings.vector_db_path
        self.collection_name = collection_name or settings.collection_name
        self.embedder = embedder or EmbedderFactory.create()
        self.batch_size = batch_size
        self.embed_chunk_size = embed_chunk_size
        self.doc_quota = doc_quota

        # 确保目录存在
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        try:
            self._client = chromadb.PersistentClient(
                path=self.db_path,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                f"向量存储初始化完成: collection={self.collection_name}, "
                f"db_path={self.db_path}, batch_size={batch_size}"
            )
        except Exception as e:
            logger.error(f"向量存储初始化失败: {e}")
            raise VectorStoreError(f"初始化失败: {e}")

    def _check_quota(self, additional_docs: int = 0) -> None:
        """检查存储配额。

        Args:
            additional_docs: 即将添加的文档数。

        Raises:
            VectorStoreError: 超出配额时抛出。
        """
        if self.doc_quota <= 0:
            return

        try:
            current_count = self._collection.count()
            if current_count + additional_docs > self.doc_quota:
                raise VectorStoreError(
                    f"存储配额 exceeded: 当前 {current_count} + 新增 {additional_docs} "
                    f"> 配额 {self.doc_quota}"
                )
            # 预警：达到 80% 配额
            if current_count + additional_docs > self.doc_quota * 0.8:
                logger.warning(
                    f"存储配额预警: 当前 {current_count} 条，"
                    f"配额 {self.doc_quota} 条"
                )
        except VectorStoreError:
            raise
        except Exception as e:
            logger.warning(f"配额检查失败: {e}")

    def _embed_in_chunks(self, documents: list[str]) -> list[list[float]]:
        """流式编码：将大列表分 chunk 编码，避免 OOM。

        Args:
            documents: 文档文本列表。

        Returns:
            向量列表。
        """
        if len(documents) <= self.embed_chunk_size:
            return self.embedder.embed(documents)

        logger.info(
            f"流式编码: {len(documents)} 条文档，"
            f"chunk_size={self.embed_chunk_size}"
        )
        all_embeddings: list[list[float]] = []
        for i in range(0, len(documents), self.embed_chunk_size):
            chunk = documents[i : i + self.embed_chunk_size]
            chunk_embeddings = self.embedder.embed(chunk)
            all_embeddings.extend(chunk_embeddings)

        return all_embeddings

    def add_documents(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        """添加文档到向量库（支持批量写入）。

        Args:
            documents: 文档文本列表。
            metadatas: 元数据列表，与 documents 一一对应。
            ids: 文档 ID 列表，为 None 时自动生成 UUID。

        Returns:
            文档 ID 列表。
        """
        if not documents:
            return []

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]

        if metadatas is None:
            metadatas = [{"source": "unknown"} for _ in documents]

        # 配额检查
        self._check_quota(len(documents))

        try:
            # 流式编码
            embeddings = self._embed_in_chunks(documents)

            # 批量写入（分批提交）
            total = len(documents)
            if total <= self.batch_size:
                # 小批量直接写入
                self._collection.add(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
            else:
                # 大批量分批写入
                for i in range(0, total, self.batch_size):
                    end = min(i + self.batch_size, total)
                    self._collection.add(
                        ids=ids[i:end],
                        documents=documents[i:end],
                        embeddings=embeddings[i:end],
                        metadatas=metadatas[i:end],
                    )
                    logger.debug(f"批量写入进度: {end}/{total}")

            logger.info(f"成功添加 {len(documents)} 条文档到向量库")
            return ids
        except VectorStoreError:
            raise
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            raise VectorStoreError(f"添加文档失败: {e}")

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """相似度检索。

        Args:
            query: 查询文本。
            top_k: 返回结果数量，默认从配置读取。
            filter_dict: 元数据过滤条件。

        Returns:
            检索结果列表，每条包含 id、document、metadata、distance。
        """
        top_k = top_k or settings.top_k

        try:
            query_embedding = self.embedder.embed_query(query)
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_dict,
                include=["documents", "metadatas", "distances"],
            )

            # 整理结果
            output = []
            for i in range(len(results["ids"][0])):
                output.append(
                    {
                        "id": results["ids"][0][i],
                        "document": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i],
                        "score": 1.0 - float(results["distances"][0][i]),
                    }
                )

            logger.info(f"检索完成: query='{query[:50]}...', 返回 {len(output)} 条结果")
            return output
        except Exception as e:
            logger.error(f"检索失败: {e}")
            raise VectorStoreError(f"检索失败: {e}")

    def delete(self, ids: list[str]) -> None:
        """删除指定文档。

        Args:
            ids: 文档 ID 列表。
        """
        try:
            # 分批删除
            for i in range(0, len(ids), self.batch_size):
                batch = ids[i : i + self.batch_size]
                self._collection.delete(ids=batch)
                logger.debug(f"批量删除进度: {min(i + self.batch_size, len(ids))}/{len(ids)}")

            logger.info(f"已删除 {len(ids)} 条文档")
        except Exception as e:
            logger.error(f"删除文档失败: {e}")
            raise VectorStoreError(f"删除失败: {e}")

    def update(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """更新文档。

        Args:
            ids: 文档 ID 列表。
            documents: 新文档内容列表。
            metadatas: 新元数据列表。
        """
        try:
            embeddings = self._embed_in_chunks(documents)

            # 分批更新
            total = len(ids)
            if total <= self.batch_size:
                self._collection.update(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
            else:
                for i in range(0, total, self.batch_size):
                    end = min(i + self.batch_size, total)
                    self._collection.update(
                        ids=ids[i:end],
                        documents=documents[i:end],
                        embeddings=embeddings[i:end],
                        metadatas=metadatas[i:end] if metadatas else None,
                    )
                    logger.debug(f"批量更新进度: {end}/{total}")

            logger.info(f"已更新 {len(ids)} 条文档")
        except Exception as e:
            logger.error(f"更新文档失败: {e}")
            raise VectorStoreError(f"更新失败: {e}")

    def get_collection_stats(self) -> dict[str, Any]:
        """获取集合统计信息。

        Returns:
            包含文档数量等信息的字典。
        """
        try:
            count = self._collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "db_path": self.db_path,
                "embedding_dimension": self.embedder.dimension,
                "batch_size": self.batch_size,
                "doc_quota": self.doc_quota,
                "quota_usage": round(count / self.doc_quota * 100, 2) if self.doc_quota > 0 else 0,
            }
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            raise VectorStoreError(f"获取统计失败: {e}")

    def reset(self) -> None:
        """清空集合（谨慎使用）。"""
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.warning(f"集合 {self.collection_name} 已清空")
        except Exception as e:
            logger.error(f"清空集合失败: {e}")
            raise VectorStoreError(f"清空失败: {e}")
