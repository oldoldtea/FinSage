"""动态分析策略模块单元测试。"""

import pytest

from core.dynamic_analyzer import (
    AnalysisHorizon,
    AnalysisStrategy,
    DynamicAnalyzer,
)


class TestAnalysisHorizon:
    """测试分析周期枚举。"""

    def test_enum_values(self):
        """测试枚举值。"""
        assert AnalysisHorizon.SHORT_TERM.value == "short"
        assert AnalysisHorizon.MEDIUM_TERM.value == "medium"
        assert AnalysisHorizon.LONG_TERM.value == "long"
        assert AnalysisHorizon.UNKNOWN.value == "unknown"


class TestAnalysisStrategy:
    """测试分析策略。"""

    def test_init(self):
        """测试初始化。"""
        strategy = AnalysisStrategy(
            horizon=AnalysisHorizon.SHORT_TERM,
            macro_weight=0.3,
            technical_weight=0.7,
            alternative_weight=0.0,
            description="短期策略",
        )
        assert strategy.macro_weight == 0.3
        assert strategy.technical_weight == 0.7
        assert strategy.horizon == AnalysisHorizon.SHORT_TERM

    def test_to_dict(self):
        """测试序列化。"""
        strategy = AnalysisStrategy(
            horizon=AnalysisHorizon.LONG_TERM,
            macro_weight=0.8,
            technical_weight=0.2,
            alternative_weight=0.0,
            description="长期策略",
        )
        data = strategy.to_dict()
        assert data["horizon"] == "long"
        assert data["macro_weight"] == 0.8
        assert data["technical_weight"] == 0.2


class TestDynamicAnalyzer:
    """测试动态分析器。"""

    def test_detect_horizon_short(self):
        """测试短期检测。"""
        queries = [
            "短期怎么看",
            "今天会涨吗",
            "短线交易机会",
            "日内走势",
            "明天开盘",
        ]
        for query in queries:
            horizon = DynamicAnalyzer.detect_horizon(query)
            assert horizon == AnalysisHorizon.SHORT_TERM, f"'{query}' 应识别为短期"

    def test_detect_horizon_medium(self):
        """测试中期检测。"""
        queries = [
            "中期走势如何",
            "波段操作",
            "1个月后的情况",
            "季度展望",
        ]
        for query in queries:
            horizon = DynamicAnalyzer.detect_horizon(query)
            assert horizon == AnalysisHorizon.MEDIUM_TERM, f"'{query}' 应识别为中期"

    def test_detect_horizon_long(self):
        """测试长期检测。"""
        queries = [
            "长期投资价值",
            "价值投资",
            "3年后会怎样",
            "十年持有",
        ]
        for query in queries:
            horizon = DynamicAnalyzer.detect_horizon(query)
            assert horizon == AnalysisHorizon.LONG_TERM, f"'{query}' 应识别为长期"

    def test_detect_horizon_unknown(self):
        """测试未知周期。"""
        query = "分析一下这个事件"
        horizon = DynamicAnalyzer.detect_horizon(query)
        assert horizon == AnalysisHorizon.UNKNOWN

    def test_get_strategy_short(self):
        """测试短期策略。"""
        strategy = DynamicAnalyzer.get_strategy(AnalysisHorizon.SHORT_TERM)
        assert strategy.macro_weight == 0.3
        assert strategy.technical_weight == 0.7
        assert strategy.alternative_weight == 0.0

    def test_get_strategy_medium(self):
        """测试中期策略。"""
        strategy = DynamicAnalyzer.get_strategy(AnalysisHorizon.MEDIUM_TERM)
        assert strategy.macro_weight == 0.5
        assert strategy.technical_weight == 0.5

    def test_get_strategy_long(self):
        """测试长期策略。"""
        strategy = DynamicAnalyzer.get_strategy(AnalysisHorizon.LONG_TERM)
        assert strategy.macro_weight == 0.8
        assert strategy.technical_weight == 0.2

    def test_get_strategy_unknown(self):
        """测试未知策略。"""
        strategy = DynamicAnalyzer.get_strategy(AnalysisHorizon.UNKNOWN)
        assert strategy.macro_weight == 0.4
        assert strategy.technical_weight == 0.4
        assert strategy.alternative_weight == 0.2

    def test_build_prompt(self):
        """测试 Prompt 构建。"""
        query = "短期走势如何"
        result = DynamicAnalyzer.build_prompt(query)

        assert "system_prompt" in result
        assert "user_prompt" in result
        assert "strategy" in result
        assert result["horizon"] == "short"
        assert "短期分析要求" in result["system_prompt"]

    def test_build_prompt_long_term(self):
        """测试长期 Prompt。"""
        query = "长期投资价值分析"
        result = DynamicAnalyzer.build_prompt(query)

        assert result["horizon"] == "long"
        assert "长期分析要求" in result["system_prompt"]

    def test_build_prompt_with_horizon(self):
        """测试指定周期的 Prompt。"""
        query = "分析一下"
        result = DynamicAnalyzer.build_prompt(
            query, horizon=AnalysisHorizon.MEDIUM_TERM
        )
        assert result["horizon"] == "medium"
        assert "中期分析要求" in result["system_prompt"]

    def test_adjust_weights(self):
        """测试权重调整。"""
        strategy = DynamicAnalyzer.adjust_weights(
            AnalysisHorizon.SHORT_TERM,
            macro_override=0.5,
            technical_override=0.5,
        )
        assert strategy.macro_weight == 0.5
        assert strategy.technical_weight == 0.5
        assert "手动调整" in strategy.description

    def test_system_prompt_content(self):
        """测试系统 Prompt 内容完整性。"""
        result = DynamicAnalyzer.build_prompt("短期分析")
        prompt = result["system_prompt"]

        assert "宏观逻辑权重" in prompt
        assert "技术分析权重" in prompt
        assert "输出要求" in prompt
        assert "JSON" in prompt
