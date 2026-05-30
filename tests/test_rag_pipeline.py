"""RAG 检索增强流程单元测试。"""

import pytest
from unittest.mock import MagicMock

from core.rag_pipeline import RAGPipeline, RAGPipelineError


class TestRAGPipeline:
    """测试 RAG 流程。"""

    @pytest.fixture
    def mock_vector_store(self):
        """提供模拟向量存储。"""
        store = MagicMock()
        store.search.return_value = [
            {"document": " doc1 ", "score": 0.9, "metadata": {"source": "s1"}},
            {"document": " doc2 ", "score": 0.8, "metadata": {}},
        ]
        return store

    @pytest.fixture
    def pipeline(self, mock_vector_store):
        """提供 RAG 流程实例。"""
        return RAGPipeline(vector_store=mock_vector_store, top_k=3)

    def test_retrieve_success(self, pipeline, mock_vector_store):
        """测试检索成功。"""
        results = pipeline.retrieve("query")
        assert len(results) == 2
        mock_vector_store.search.assert_called_once_with(query="query", top_k=3, filter_dict=None)

    def test_retrieve_with_filter(self, pipeline, mock_vector_store):
        """测试带过滤条件的检索。"""
        pipeline.retrieve("query", filter_dict={"source": "test"})
        mock_vector_store.search.assert_called_once_with(
            query="query", top_k=3, filter_dict={"source": "test"}
        )

    def test_retrieve_failure(self, pipeline, mock_vector_store):
        """测试检索失败时抛出异常。"""
        mock_vector_store.search.side_effect = Exception("db error")
        with pytest.raises(RAGPipelineError, match="db error"):
            pipeline.retrieve("query")

    def test_build_context_with_results(self, pipeline):
        """测试构建上下文。"""
        results = [
            {"document": "doc1", "score": 0.95, "metadata": {"source": "wiki"}},
            {"document": "doc2", "score": 0.85, "metadata": {}},
        ]
        context = pipeline.build_context(results)
        assert "【参考1】[来源: wiki]（相关度: 95.00%）" in context
        assert "doc1" in context
        assert "【参考2】（相关度: 85.00%）" in context
        assert "doc2" in context

    def test_build_context_empty(self, pipeline):
        """测试空检索结果返回空字符串。"""
        assert pipeline.build_context([]) == ""

    def test_build_context_truncation(self, pipeline):
        """测试上下文截断。"""
        pipeline.max_context_length = 50
        results = [{"document": "a" * 100, "score": 0.9, "metadata": {}}]
        context = pipeline.build_context(results)
        assert "...（上下文已截断）" in context
        assert len(context) <= 50 + len("\n...（上下文已截断）")

    def test_augment_prompt_with_context(self, pipeline):
        """测试增强 Prompt（有上下文）。"""
        base = "问题: {query}\n背景: {context}"
        result = pipeline.augment_prompt("q", base)
        assert "问题: q" in result
        assert "背景:" in result
        assert "【参考1】" in result

    def test_augment_prompt_empty_context(self, pipeline, mock_vector_store):
        """测试增强 Prompt（无检索结果）。"""
        mock_vector_store.search.return_value = []
        base = "问题: {query}\n背景: {context}"
        result = pipeline.augment_prompt("q", base)
        assert "暂无相关背景知识" in result

    def test_augment_prompt_fallback(self, pipeline, mock_vector_store):
        """测试检索失败时降级。"""
        mock_vector_store.search.side_effect = Exception("fail")
        base = "问题: {query}\n背景: {context}"
        result = pipeline.augment_prompt("q", base, fallback_on_error=True)
        assert "知识库检索暂时不可用" in result

    def test_augment_prompt_no_fallback(self, pipeline, mock_vector_store):
        """测试检索失败时不降级。"""
        mock_vector_store.search.side_effect = Exception("fail")
        with pytest.raises(RAGPipelineError):
            pipeline.augment_prompt("q", "base", fallback_on_error=False)

    def test_get_retrieval_stats_empty(self, pipeline):
        """测试空结果统计。"""
        stats = pipeline.get_retrieval_stats([])
        assert stats == {"count": 0, "avg_score": 0.0, "max_score": 0.0}

    def test_get_retrieval_stats_with_results(self, pipeline):
        """测试非空结果统计。"""
        results = [
            {"score": 0.9},
            {"score": 0.7},
            {"score": 0.5},
        ]
        stats = pipeline.get_retrieval_stats(results)
        assert stats["count"] == 3
        assert stats["avg_score"] == pytest.approx(0.7)
        assert stats["max_score"] == pytest.approx(0.9)
        assert stats["min_score"] == pytest.approx(0.5)

    def test_get_retrieval_stats_missing_score(self, pipeline):
        """测试缺失 score 字段时的统计。"""
        results = [{}, {"score": 0.8}]
        stats = pipeline.get_retrieval_stats(results)
        assert stats["count"] == 2
        assert stats["avg_score"] == pytest.approx(0.4)
