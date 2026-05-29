"""Agent 异步分析单元测试。"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from core.agent import EventAnalysisAgent


class TestAgentAsync:
    """测试 Agent 异步分析功能。"""

    @pytest.fixture
    def mock_agent(self):
        """创建带有 Mock 组件的 Agent。"""
        mock_llm = MagicMock()
        mock_llm.complete.return_value = '{"summary": "测试", "sentiment": "利好", "confidence": 0.8}'

        mock_analyzer = MagicMock()
        mock_analyzer.analyze.return_value = {
            "event_summary": "测试事件",
            "sentiment": "利好",
            "confidence": 0.8,
            "logic": {"direct": "直接", "indirect": "间接", "capital": "资金"},
            "impact": {"short_term": "短期", "medium_term": "中期", "related_sectors": []},
            "uncertainty": {"assumptions": [], "risks": []},
            "strategy": {},
            "horizon": "short",
            "thinking_models": [],
            "conclusion": {},
        }
        mock_analyzer.format_output.return_value = "格式化输出"

        agent = EventAnalysisAgent.__new__(EventAnalysisAgent)
        agent.llm = mock_llm
        agent.analyzer = mock_analyzer
        agent.collector = MagicMock()
        agent.rag = MagicMock()
        agent.classifier = MagicMock()
        agent.thinking_store = MagicMock()
        agent.conflict_resolver = MagicMock()
        agent.dynamic = MagicMock()

        return agent, mock_analyzer

    @pytest.mark.asyncio
    async def test_async_analyze_event(self, mock_agent):
        """测试异步分析单个事件。"""
        agent, mock_analyzer = mock_agent

        # 模拟 analyze_event 返回结果
        agent.analyze_event = MagicMock(return_value={
            "success": True,
            "result": {"sentiment": "利好"},
            "formatted_output": "测试输出",
        })

        result = await agent.async_analyze_event("测试事件")

        assert result["success"] is True
        assert result["result"]["sentiment"] == "利好"
        agent.analyze_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_batch_analyze_async(self, mock_agent):
        """测试批量异步分析。"""
        agent, _ = mock_agent

        call_count = [0]

        def mock_analyze(text, use_rag=True, horizon=None):
            call_count[0] += 1
            return {
                "success": True,
                "result": {"text": text},
                "formatted_output": f"结果{call_count[0]}",
            }

        agent.analyze_event = mock_analyze

        texts = ["事件1", "事件2", "事件3"]
        results = await agent.batch_analyze_async(texts, max_concurrency=2)

        assert len(results) == 3
        assert all(r["success"] for r in results)
        assert call_count[0] == 3

    @pytest.mark.asyncio
    async def test_batch_analyze_async_with_errors(self, mock_agent):
        """测试批量异步分析中的错误处理。"""
        agent, _ = mock_agent

        def mock_analyze(text, use_rag=True, horizon=None):
            if text == "事件2":
                raise Exception("模拟错误")
            return {"success": True, "result": {}, "formatted_output": "OK"}

        agent.analyze_event = mock_analyze

        texts = ["事件1", "事件2", "事件3"]
        results = await agent.batch_analyze_async(texts, max_concurrency=2)

        assert len(results) == 3
        assert results[0]["success"] is True
        assert results[1]["success"] is False
        assert results[2]["success"] is True

    def test_batch_analyze_sync(self, mock_agent):
        """测试同步批量分析（向后兼容）。"""
        agent, _ = mock_agent

        agent.analyze_event = MagicMock(side_effect=[
            {"success": True, "result": {"i": 1}},
            {"success": True, "result": {"i": 2}},
        ])

        results = agent.batch_analyze(["事件1", "事件2"])

        assert len(results) == 2
        assert agent.analyze_event.call_count == 2
