"""冲突检测与消解模块单元测试。"""

import pytest

from core.conflict_resolver import (
    Conclusion,
    ConflictDetector,
    ConflictResolver,
)


class TestConclusion:
    """测试结论实体。"""

    def test_init(self):
        """测试初始化。"""
        c = Conclusion(
            content="看涨",
            confidence=0.8,
            applicable_conditions=["流动性宽松"],
            historical_cases=[],
        )
        assert c.content == "看涨"
        assert c.confidence == 0.8
        assert c.status == "active"
        assert c.conclusion_id.startswith("c_")

    def test_to_dict(self):
        """测试序列化。"""
        c = Conclusion(
            content="看跌",
            confidence=0.6,
            applicable_conditions=[],
            historical_cases=[{"case": "案例"}],
            status="deprecated",
        )
        data = c.to_dict()
        assert data["content"] == "看跌"
        assert data["status"] == "deprecated"

    def test_from_dict(self):
        """测试反序列化。"""
        data = {
            "content": "中性",
            "confidence": 0.5,
            "applicable_conditions": [],
            "historical_cases": [],
            "conclusion_id": "c_test",
            "status": "active",
        }
        c = Conclusion.from_dict(data)
        assert c.content == "中性"
        assert c.conclusion_id == "c_test"


class TestConflictDetector:
    """测试冲突检测器。"""

    @pytest.fixture
    def detector(self):
        """创建检测器（无 LLM）。"""
        return ConflictDetector(llm=None)

    def test_keyword_detect_direct_conflict(self, detector):
        """测试关键词检测直接冲突。"""
        old = Conclusion("强烈看涨，建议买入", 0.8, [], [])
        new = Conclusion("看跌，建议卖出", 0.7, [], [])

        result = detector._keyword_detect(old, new)
        assert result["is_conflict"] is True
        assert result["type"] == "direct"
        assert result["severity"] == "high"

    def test_keyword_detect_no_conflict(self, detector):
        """测试无冲突。"""
        old = Conclusion("短期看涨", 0.8, [], [])
        new = Conclusion("短期看涨", 0.7, [], [])

        result = detector._keyword_detect(old, new)
        assert result["is_conflict"] is False
        assert result["type"] == "none"

    def test_keyword_detect_same_direction(self, detector):
        """测试同向不冲突。"""
        old = Conclusion("看涨", 0.8, [], [])
        new = Conclusion("看多", 0.7, [], [])

        result = detector._keyword_detect(old, new)
        assert result["is_conflict"] is False


class TestConflictResolver:
    """测试冲突消解器。"""

    @pytest.fixture
    def resolver(self):
        """创建消解器。"""
        return ConflictResolver()

    def test_resolve_no_conflict(self, resolver):
        """测试无冲突情况。"""
        old = Conclusion("看涨", 0.8, [], [])
        new = Conclusion("看涨", 0.7, [], [])

        result = resolver.resolve(old, new)
        assert result["action"] == "accept"
        assert len(result["conclusions"]) == 2

    def test_resolve_direct_conflict(self, resolver):
        """测试直接冲突消解。"""
        old = Conclusion("看涨买入", 0.8, [], [])
        new = Conclusion("看跌卖出", 0.7, [], [])

        result = resolver.resolve(old, new)
        assert result["action"] == "deprecate_old"
        # 旧结论应被标记 deprecated
        assert any(
            c.status == "deprecated" and c.content.startswith("看涨")
            for c in result["conclusions"]
        )
        # 新结论应保留 active
        assert any(
            c.status == "active" and "看跌" in c.content
            for c in result["conclusions"]
        )

    def test_resolve_scope_conflict(self, resolver):
        """测试范围冲突消解。"""
        old = Conclusion("适用于科技股", 0.8, ["科技股"], [])
        new = Conclusion("适用于全市场", 0.7, ["全市场"], [])

        # 手动构造 scope 冲突检测
        detection = {
            "is_conflict": True,
            "type": "scope",
            "reason": "适用范围不同",
            "severity": "medium",
        }
        result = resolver._resolve_scope(old, new, detection)

        assert result["action"] == "merge_scope"
        # 两者都应保留
        assert len(result["conclusions"]) == 2

    def test_resolve_temporal_conflict(self, resolver):
        """测试时效冲突消解。"""
        old = Conclusion("短期看涨", 0.8, [], [])
        new = Conclusion("长期看跌", 0.7, [], [])

        detection = {
            "is_conflict": True,
            "type": "temporal",
            "reason": "时间维度不同",
            "severity": "low",
        }
        result = resolver._resolve_temporal(old, new, detection)

        assert result["action"] == "temporal_mark"
        # 两者都应保留
        assert len(result["conclusions"]) == 2
        # 都应包含 TEMPORAL 标记
        assert all("[TEMPORAL]" in c.content for c in result["conclusions"])

    def test_batch_resolve(self, resolver):
        """测试批量消解。"""
        conclusions = [
            Conclusion("看涨", 0.8, [], []),
            Conclusion("中性", 0.6, [], []),
        ]
        new = Conclusion("看跌", 0.7, [], [])

        result = resolver.batch_resolve(conclusions, new)
        assert "conflict_results" in result
        assert "final_conclusions" in result
        assert len(result["conflict_results"]) == 2
