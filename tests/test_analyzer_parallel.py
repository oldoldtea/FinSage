"""EventAnalyzer 并行化单元测试。"""

from unittest.mock import MagicMock, patch

import pytest

from core.analyzer import AnalysisError, EventAnalyzer
from core.dynamic_analyzer import AnalysisHorizon, AnalysisStrategy


class TestEventAnalyzerParallel:
    """测试 EventAnalyzer LLM 并行调用。"""

    @pytest.fixture
    def mock_analyzer(self):
        """创建带有 Mock LLM 的 Analyzer。"""
        mock_llm = MagicMock()
        mock_llm.complete.return_value = '{"summary": "测试", "sentiment": "利好", "confidence": 0.8}'

        mock_rag = MagicMock()
        mock_rag.augment_prompt.return_value = "增强后的提示"

        mock_classifier = MagicMock()
        mock_classifier.process_resource.return_value = {
            "classification": {"category": "macro", "subcategory": "monetary"},
            "text": "测试文本",
            "metadata": {},
        }

        mock_thinking_store = MagicMock()
        mock_thinking_store.vector_store.search.return_value = []

        mock_conflict_resolver = MagicMock()

        analyzer = EventAnalyzer(
            llm=mock_llm,
            rag_pipeline=mock_rag,
            resource_classifier=mock_classifier,
            thinking_model_store=mock_thinking_store,
            conflict_resolver=mock_conflict_resolver,
        )
        return analyzer, mock_llm

    def test_analyze_parallel_enabled(self, mock_analyzer):
        """测试并行分析模式。"""
        analyzer, mock_llm = mock_analyzer

        # 设置不同的返回值
        def side_effect(prompt, system_prompt="", **kwargs):
            if "定性" in system_prompt or "summary" in system_prompt:
                return '{"summary": "降准利好", "sentiment": "利好", "confidence": 0.85}'
            elif "影响推演" in system_prompt or "short_term" in system_prompt:
                return '{"short_term": "银行板块上涨", "medium_term": "流动性改善", "related_sectors": ["银行", "地产"]}'
            elif "不确定性" in system_prompt or "assumptions" in system_prompt:
                return '{"assumptions": ["政策落地"], "risks": ["效果不及预期"]}'
            elif "逻辑拆解" in system_prompt or "direct" in system_prompt:
                return '{"direct": "直接影响", "indirect": "间接传导", "capital": "资金面"}'
            return '{}'

        mock_llm.complete.side_effect = side_effect

        result = analyzer.analyze("央行降准", use_parallel=True)

        assert result["sentiment"] == "利好"
        # confidence 经过校准后可能变化，检查原始 confidence
        assert result.get("raw_confidence", result["confidence"]) == 0.85
        assert result["impact"]["short_term"] == "银行板块上涨"
        assert "uncertainty" in result

    def test_analyze_sequential_fallback(self, mock_analyzer):
        """测试串行回退模式。"""
        analyzer, mock_llm = mock_analyzer

        def side_effect(prompt, system_prompt="", **kwargs):
            if "定性" in system_prompt:
                return '{"summary": "测试", "sentiment": "中性", "confidence": 0.5}'
            elif "影响推演" in system_prompt:
                return '{"short_term": "短期", "medium_term": "中期", "related_sectors": []}'
            elif "不确定性" in system_prompt:
                return '{"assumptions": [], "risks": []}'
            elif "逻辑拆解" in system_prompt:
                return '{"direct": "直接", "indirect": "间接", "capital": "资金"}'
            return '{}'

        mock_llm.complete.side_effect = side_effect

        result = analyzer.analyze("测试事件", use_parallel=False)

        assert result["sentiment"] == "中性"

    def test_parallel_method_exists(self, mock_analyzer):
        """测试并行方法存在且可调用。"""
        analyzer, _ = mock_analyzer
        assert hasattr(analyzer, '_analyze_parallel')

    def test_parallel_error_handling(self, mock_analyzer):
        """测试并行任务失败时的容错处理。"""
        analyzer, mock_llm = mock_analyzer

        call_count = [0]

        def side_effect(prompt, system_prompt="", **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # 定性失败
                raise Exception("API 错误")
            elif "影响推演" in system_prompt:
                return '{"short_term": "短期", "medium_term": "中期", "related_sectors": []}'
            elif "不确定性" in system_prompt:
                return '{"assumptions": [], "risks": []}'
            elif "逻辑拆解" in system_prompt:
                return '{"direct": "直接", "indirect": "间接", "capital": "资金"}'
            return '{}'

        mock_llm.complete.side_effect = side_effect

        # 即使定性失败，也应该返回结果（使用默认值）
        result = analyzer.analyze("测试", use_parallel=True)
        assert result is not None
