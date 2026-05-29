"""Agent 模块单元测试。"""

from unittest.mock import MagicMock

import pytest

from core.agent import AgentError, EventAnalysisAgent


class TestEventAnalysisAgent:
    """测试事件分析 Agent。"""

    @pytest.fixture
    def mock_analyzer(self):
        """提供模拟分析器。"""
        analyzer = MagicMock()
        analyzer.analyze.return_value = {
            "event_summary": "测试事件",
            "sentiment": "利好",
            "confidence": 0.8,
            "logic": {"direct": "直接", "indirect": "间接", "capital": "资金"},
            "impact": {"short_term": "短期", "medium_term": "中期", "related_sectors": []},
            "uncertainty": {"assumptions": [], "risks": []},
        }
        analyzer.format_output.return_value = "【事件定性】\n测试事件\n\n【利好/利空判断】\n利好（置信度 80%）"
        return analyzer

    @pytest.fixture
    def agent(self, mock_analyzer):
        """提供 Agent 实例。"""
        mock_llm = MagicMock()
        mock_rag = MagicMock()
        mock_collector = MagicMock()

        return EventAnalysisAgent(
            llm=mock_llm,
            analyzer=mock_analyzer,
            data_collector=mock_collector,
            rag_pipeline=mock_rag,
        )

    def test_analyze_event_success(self, agent, mock_analyzer):
        """测试事件分析成功。"""
        result = agent.analyze_event("某公司发布利好")

        assert result["success"] is True
        assert "formatted_output" in result
        assert "elapsed_seconds" in result
        assert "disclaimer" in result
        mock_analyzer.analyze.assert_called_once()

    def test_analyze_event_empty_input(self, agent):
        """测试空输入处理。"""
        from core.agent import AgentError
        with pytest.raises(AgentError):
            agent.analyze_event("")

    def test_analyze_with_context(self, agent, mock_analyzer):
        """测试带行情数据的分析。"""
        agent.collector.get_realtime_quote.return_value = {
            "stock_code": "600519",
            "latest_price": 1800.0,
        }

        result = agent.analyze_with_context("某公司利好", stock_code="600519")

        assert result["success"] is True
        assert "context" in result
        agent.collector.get_realtime_quote.assert_called_once_with("600519")

    def test_batch_analyze(self, agent, mock_analyzer):
        """测试批量分析。"""
        texts = ["事件1", "事件2", "事件3"]
        results = agent.batch_analyze(texts)

        assert len(results) == 3
        assert mock_analyzer.analyze.call_count == 3

    def test_health_check(self, agent):
        """测试健康检查。"""
        agent.llm.complete.return_value = "测试响应"
        agent.rag.vector_store.get_collection_stats.return_value = {
            "document_count": 10,
        }
        agent.collector._sources = [MagicMock(name="akshare")]

        status = agent.health_check()

        assert "llm" in status
        assert "rag" in status
        assert "data_collector" in status
        assert "overall" in status
