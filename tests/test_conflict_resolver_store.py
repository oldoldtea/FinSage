"""冲突消解持久化单元测试。"""

import tempfile

import pytest

from core.conflict_resolver import Conclusion, ConclusionStore


class TestConclusionStore:
    """测试结论持久化存储。"""

    @pytest.fixture
    def temp_store(self):
        """提供临时存储实例。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConclusionStore(db_path=f"{tmpdir}/conclusions.db")
            yield store
            store.clear()

    def test_save_and_load(self, temp_store):
        """测试保存和加载。"""
        conclusion = Conclusion(
            content="测试结论",
            confidence=0.85,
            applicable_conditions=["条件1", "条件2"],
            historical_cases=[{"case": "案例1"}],
            source="test",
        )

        temp_store.save(conclusion)
        loaded = temp_store.load(conclusion.conclusion_id)

        assert loaded is not None
        assert loaded.content == "测试结论"
        assert loaded.confidence == 0.85
        assert loaded.applicable_conditions == ["条件1", "条件2"]
        assert loaded.historical_cases == [{"case": "案例1"}]
        assert loaded.source == "test"

    def test_load_not_found(self, temp_store):
        """测试加载不存在的结论。"""
        result = temp_store.load("不存在的ID")
        assert result is None

    def test_load_all(self, temp_store):
        """测试加载全部结论。"""
        for i in range(3):
            c = Conclusion(
                content=f"结论{i}",
                confidence=0.5 + i * 0.1,
                applicable_conditions=[],
                historical_cases=[],
                status="active" if i < 2 else "deprecated",
            )
            temp_store.save(c)

        all_active = temp_store.load_all(status="active")
        assert len(all_active) == 2

        all_deprecated = temp_store.load_all(status="deprecated")
        assert len(all_deprecated) == 1

    def test_load_all_limit(self, temp_store):
        """测试加载数量限制。"""
        for i in range(10):
            c = Conclusion(
                content=f"结论{i}",
                confidence=0.5,
                applicable_conditions=[],
                historical_cases=[],
            )
            temp_store.save(c)

        results = temp_store.load_all(limit=5)
        assert len(results) == 5

    def test_update_existing(self, temp_store):
        """测试更新已存在的结论。"""
        c = Conclusion(
            content="原始内容",
            confidence=0.5,
            applicable_conditions=[],
            historical_cases=[],
        )
        temp_store.save(c)

        # 修改后保存
        c.content = "更新内容"
        c.status = "deprecated"
        temp_store.save(c)

        loaded = temp_store.load(c.conclusion_id)
        assert loaded.content == "更新内容"
        assert loaded.status == "deprecated"

    def test_clear(self, temp_store):
        """测试清空。"""
        c = Conclusion(content="测试", confidence=0.5, applicable_conditions=[], historical_cases=[])
        temp_store.save(c)

        count = temp_store.clear()
        assert count == 1
        assert temp_store.load(c.conclusion_id) is None
