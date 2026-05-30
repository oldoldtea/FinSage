"""RAG 检索增强流程模块。

实现 Query 向量化 → Top-K 相似检索 → 上下文拼接的完整 RAG 流程。
"""

from typing import Any

from config import settings
from knowledge.vector_store import VectorStore
from utils.logger import get_logger

logger = get_logger()


class RAGPipelineError(Exception):
    """RAG 流程异常。"""

    pass


class RAGPipeline:
    """RAG 检索增强流程。

    将用户查询与知识库检索结果结合，生成增强后的上下文。
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        top_k: int | None = None,
        max_context_length: int = 4000,
    ) -> None:
        """初始化 RAG 流程。

        Args:
            vector_store: 向量存储实例，为 None 时自动创建。
            top_k: 检索结果数量，默认从配置读取。
            max_context_length: 上下文最大长度限制。
        """
        self.vector_store = vector_store or VectorStore()
        self.top_k = top_k or settings.top_k
        self.max_context_length = max_context_length

    def retrieve(self, query: str, filter_dict: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """执行相似度检索。

        Args:
            query: 用户查询文本。
            filter_dict: 元数据过滤条件。

        Returns:
            检索结果列表。
        """
        try:
            results = self.vector_store.search(
                query=query,
                top_k=self.top_k,
                filter_dict=filter_dict,
            )
            logger.info(f"RAG 检索完成: '{query[:50]}...' -> {len(results)} 条结果")
            return results
        except Exception as e:
            logger.error(f"RAG 检索失败: {e}")
            raise RAGPipelineError(f"检索失败: {e}")

    def build_context(self, retrieval_results: list[dict[str, Any]]) -> str:
        """将检索结果构建为上下文字符串。

        Args:
            retrieval_results: 检索结果列表。

        Returns:
            拼接后的上下文文本。
        """
        if not retrieval_results:
            return ""

        context_parts = []
        for i, result in enumerate(retrieval_results, 1):
            doc_text = result.get("document", "")
            score = result.get("score", 0.0)
            metadata = result.get("metadata", {})

            # 构建来源标注
            source_info = ""
            if metadata.get("source"):
                source_info = f"[来源: {metadata['source']}]"

            part = f"【参考{i}】{source_info}（相关度: {score:.2%}）\n{doc_text}\n"
            context_parts.append(part)

        context = "\n".join(context_parts)

        # 截断至最大长度
        if len(context) > self.max_context_length:
            context = context[: self.max_context_length] + "\n...（上下文已截断）"
            logger.warning(f"上下文已截断至 {self.max_context_length} 字符")

        return context

    def augment_prompt(
        self,
        query: str,
        base_prompt: str,
        filter_dict: dict[str, Any] | None = None,
        fallback_on_error: bool = True,
    ) -> str:
        """将检索结果增强到 Prompt 中。

        Args:
            query: 用户查询。
            base_prompt: 基础 Prompt 模板。
            filter_dict: 元数据过滤条件。
            fallback_on_error: 检索失败时是否降级为无上下文模式。

        Returns:
            增强后的完整 Prompt。
        """
        try:
            retrieval_results = self.retrieve(query, filter_dict=filter_dict)
        except RAGPipelineError as e:
            if fallback_on_error:
                logger.warning(f"RAG 检索失败，降级为无上下文模式: {e}")
                return base_prompt.replace("{query}", query).replace("{context}", "知识库检索暂时不可用，基于模型内置知识分析。")
            raise

        context = self.build_context(retrieval_results)

        if not context:
            logger.warning("未检索到相关知识，使用原始 Prompt")
            return base_prompt.replace("{query}", query).replace("{context}", "暂无相关背景知识。")

        augmented = base_prompt.replace("{query}", query).replace("{context}", context)
        return augmented

    def get_retrieval_stats(self, retrieval_results: list[dict[str, Any]]) -> dict[str, Any]:
        """获取检索统计信息。

        Args:
            retrieval_results: 检索结果。

        Returns:
            统计信息字典。
        """
        if not retrieval_results:
            return {"count": 0, "avg_score": 0.0, "max_score": 0.0}

        scores = [r.get("score", 0.0) for r in retrieval_results]
        return {
            "count": len(retrieval_results),
            "avg_score": sum(scores) / len(scores),
            "max_score": max(scores),
            "min_score": min(scores),
        }
