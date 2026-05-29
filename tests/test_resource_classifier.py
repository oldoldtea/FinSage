"""资源分类模块单元测试。"""

import pytest

from knowledge.resource_classifier import ResourceClassifier


class TestResourceClassifier:
    """测试资源分类器。"""

    @pytest.fixture
    def classifier(self):
        """创建分类器实例（无 LLM）。"""
        return ResourceClassifier(llm=None)

    def test_classify_macro_by_keywords(self, classifier):
        """测试宏观关键词分类。"""
        text = "央行宣布降准0.5个百分点，释放长期流动性约1万亿元。"
        result = classifier.classify_by_keywords(text)

        assert result["category"] == "macro"
        assert result["confidence"] > 0.5
        assert "降准" in result["match_scores"]["macro"]["matched_keywords"]

    def test_classify_technical_by_keywords(self, classifier):
        """测试技术关键词分类。"""
        text = "该股今日放量突破年线，MACD金叉，KDJ指标进入超买区。"
        result = classifier.classify_by_keywords(text)

        assert result["category"] == "technical"
        assert result["confidence"] > 0.5

    def test_classify_alternative_by_keywords(self, classifier):
        """测试另类数据关键词分类。"""
        text = "北向资金今日净流入50亿，市场情绪指标显示贪婪。"
        result = classifier.classify_by_keywords(text)

        assert result["category"] == "alternative"
        assert result["confidence"] > 0.5

    def test_classify_unknown(self, classifier):
        """测试无法分类的情况。"""
        text = "今天天气不错，适合出门散步。"
        result = classifier.classify_by_keywords(text)

        assert result["category"] == "unknown"
        assert result["confidence"] == 0.0

    def test_extract_causal_chains(self, classifier):
        """测试因果链提取。"""
        text = "降准导致流动性宽松，引发股市上涨。"
        chains = classifier._extract_causal_chains(text)

        assert len(chains) > 0
        assert "降准" in chains[0]["cause"]

    def test_extract_patterns(self, classifier):
        """测试技术形态提取。"""
        text = "该股形成头肩顶形态，预示可能下跌。"
        patterns = classifier._extract_patterns(text)

        assert len(patterns) > 0
        assert patterns[0]["name"] == "头肩顶"

    def test_extract_sentiment(self, classifier):
        """测试情绪指标提取。"""
        text = "市场情绪恐慌，散户纷纷割肉。"
        indicators = classifier._extract_sentiment(text)

        assert len(indicators) > 0
        assert indicators[0]["sentiment"] == "fear"

    def test_process_resource(self, classifier):
        """测试完整资源处理流程。"""
        text = "美联储宣布加息25个基点，人民币汇率承压。"
        result = classifier.process_resource(text, source="test")

        assert result["text"] == text
        assert result["metadata"]["category"] == "macro"
        assert result["metadata"]["source"] == "test"
        assert "features" in result

    def test_parse_json_response(self, classifier):
        """测试 JSON 解析。"""
        response = '{"category": "macro", "confidence": 0.9}'
        parsed = classifier._parse_json_response(response)

        assert parsed["category"] == "macro"
        assert parsed["confidence"] == 0.9

    def test_parse_json_with_markdown(self, classifier):
        """测试 Markdown 代码块中的 JSON 解析。"""
        response = '```json\n{"category": "technical"}\n```'
        parsed = classifier._parse_json_response(response)

        assert parsed["category"] == "technical"
