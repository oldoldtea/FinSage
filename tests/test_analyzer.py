"""事件分析器单元测试。"""

import json
from unittest.mock import MagicMock

import pytest

from core.analyzer import AnalysisError, EventAnalyzer


class TestEventAnalyzer:
    """测试事件分析器。"""

    @pytest.fixture
    def mock_llm(self):
        """提供模拟 LLM。"""
        llm = MagicMock()
        return llm

    @pytest.fixture
    def analyzer(self, mock_llm):
        """提供分析器实例。"""
        return EventAnalyzer(llm=mock_llm)

    def test_classify_event_success(self, analyzer, mock_llm):
        """测试事件定性成功。"""
        mock_llm.complete.return_value = json.dumps({
            "summary": "公司发布利好财报",
            "sentiment": "利好",
            "confidence": 0.9,
        })

        result = analyzer._classify_event("某公司净利润增长50%")
        assert result["sentiment"] == "利好"
        assert result["confidence"] == 0.9

    def test_classify_event_failure(self, analyzer, mock_llm):
        """测试事件定性失败时返回默认值。"""
        mock_llm.complete.side_effect = Exception("API 错误")

        result = analyzer._classify_event("某公司发布消息")
        assert result["sentiment"] == "中性"
        assert result["confidence"] == 0.0

    def test_analyze_logic_success(self, analyzer, mock_llm):
        """测试逻辑拆解成功。"""
        mock_llm.complete.return_value = json.dumps({
            "direct": "直接提升盈利",
            "indirect": "带动上下游",
            "capital": "吸引资金流入",
        })

        # Mock RAG to avoid embedding model loading in tests
        from unittest.mock import MagicMock, patch
        with patch.object(analyzer, "rag", MagicMock()) as mock_rag:
            mock_rag.augment_prompt.return_value = "mocked prompt"
            result = analyzer._analyze_logic("某公司净利润增长")
            assert result["direct"] == "直接提升盈利"
            assert result["indirect"] == "带动上下游"

    def test_predict_impact_success(self, analyzer, mock_llm):
        """测试影响推演成功。"""
        mock_llm.complete.return_value = json.dumps({
            "short_term": "股价可能上涨",
            "medium_term": "业绩持续向好",
            "related_sectors": ["半导体", "消费电子"],
        })

        result = analyzer._predict_impact("某公司发布利好")
        assert "股价可能上涨" in result["short_term"]
        assert "半导体" in result["related_sectors"]

    def test_assess_uncertainty_success(self, analyzer, mock_llm):
        """测试不确定性评估成功。"""
        mock_llm.complete.return_value = json.dumps({
            "assumptions": ["假设1", "假设2"],
            "risks": ["风险1"],
        })

        result = analyzer._assess_uncertainty("某公司事件")
        assert len(result["assumptions"]) == 2
        assert len(result["risks"]) == 1

    def test_parse_json_response_direct(self, analyzer):
        """测试直接解析 JSON。"""
        response = '{"key": "value"}'
        result = analyzer._parse_json_response(response)
        assert result["key"] == "value"

    def test_parse_json_response_code_block(self, analyzer):
        """测试解析代码块中的 JSON。"""
        response = '```json\n{"key": "value"}\n```'
        result = analyzer._parse_json_response(response)
        assert result["key"] == "value"

    def test_parse_json_response_invalid(self, analyzer):
        """测试解析无效 JSON。"""
        response = "这不是 JSON"
        result = analyzer._parse_json_response(response)
        assert "raw_response" in result

    def test_format_output(self, analyzer):
        """测试输出格式化。"""
        result = {
            "event_summary": "公司发布利好",
            "sentiment": "利好",
            "confidence": 0.85,
            "logic": {
                "direct": "直接提升",
                "indirect": "间接带动",
                "capital": "资金流入",
            },
            "impact": {
                "short_term": "短期上涨",
                "medium_term": "中期向好",
                "related_sectors": ["板块A"],
            },
            "uncertainty": {
                "assumptions": ["假设1"],
                "risks": ["风险1"],
            },
        }

        output = analyzer.format_output(result)
        assert "【事件定性】" in output
        assert "利好（置信度 85%）" in output
        assert "直接影响" in output
        assert "短期（1-3天）" in output
        assert "板块A" in output

    def test_analyze_integration(self, analyzer, mock_llm):
        """测试完整分析流程。"""
        from unittest.mock import MagicMock, patch

        mock_llm.complete.side_effect = [
            # 1. resource classifier LLM fallback (classify_by_llm)
            json.dumps({"category": "macro", "subcategory": "policy", "confidence": 0.9}),
            # 2. _classify_event
            json.dumps({"summary": "利好", "sentiment": "利好", "confidence": 0.9}),
            # 3. _analyze_logic
            json.dumps({"direct": "直接", "indirect": "间接", "capital": "资金"}),
            # 4. _predict_impact
            json.dumps({"short_term": "短期", "medium_term": "中期", "related_sectors": []}),
            # 5. _assess_uncertainty
            json.dumps({"assumptions": [], "risks": []}),
        ]

        # Mock RAG and thinking store to avoid embedding model loading
        with patch.object(analyzer, "rag", MagicMock()) as mock_rag:
            mock_rag.augment_prompt.return_value = "mocked prompt"
            with patch.object(analyzer, "thinking_store", MagicMock()) as mock_ts:
                mock_ts.vector_store.search.return_value = []
                result = analyzer.analyze("某公司发布利好公告")

        assert result["sentiment"] == "利好"
        assert result["confidence"] >= 0.9
        assert "strategy" in result
        assert "horizon" in result
