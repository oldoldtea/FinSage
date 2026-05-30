"""Store 批量导出/导入 JSON 单元测试。"""

import json
from pathlib import Path

import pytest


class TestResultStoreExportImport:
    """测试 ResultStore 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from data.result_store import AnalysisResult, ResultStore

        store = ResultStore(db_path=str(tmp_path / "test.db"))
        result = AnalysisResult(
            result_id="r1",
            event_text="测试事件",
            sentiment="bullish",
            confidence=0.85,
            horizon="short",
            stock_code="600519",
            strategy={"type": "value"},
            logic={"direct": "利好"},
            impact={"short_term": "上涨"},
            uncertainty={"risks": []},
            thinking_models=[],
            raw_result={},
            elapsed_seconds=1.0,
            created_at=1700000000.0,
        )
        store.save(result)

        export_path = tmp_path / "results.json"
        count = store.export_to_json(str(export_path))
        assert count == 1
        assert export_path.exists()

        # 验证 JSON 内容
        with open(export_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["result_id"] == "r1"

        # 导入到新 store
        store2 = ResultStore(db_path=str(tmp_path / "test2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1
        loaded = store2.get("r1")
        assert loaded is not None
        assert loaded.event_text == "测试事件"


class TestVerificationStoreExportImport:
    """测试 VerificationStore 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from core.verification import VerificationStore, VerificationResult, VerificationStatus, Direction

        store = VerificationStore(db_path=str(tmp_path / "v.db"))
        vr = VerificationResult(
            predicted_direction=Direction.BULLISH,
            actual_direction=Direction.BULLISH,
            status=VerificationStatus.CORRECT,
            actual_return=0.05,
            verification_date=1700000000.0,
            details="测试验证",
        )
        store.save("r1", "测试事件", {"direction": "bullish"}, vr)

        export_path = tmp_path / "verifications.json"
        count = store.export_to_json(str(export_path))
        assert count == 1

        store2 = VerificationStore(db_path=str(tmp_path / "v2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1


class TestIterationLogStoreExportImport:
    """测试 IterationLogStore 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from core.cognitive_iterator import IterationLogStore

        store = IterationLogStore(db_path=str(tmp_path / "it.db"))
        store.log("model_update", "m1", old_value="0.5", new_value="0.6", reason="测试")

        export_path = tmp_path / "logs.json"
        count = store.export_to_json(str(export_path))
        assert count == 1

        store2 = IterationLogStore(db_path=str(tmp_path / "it2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1


class TestStrategyEvolutionStoreExportImport:
    """测试 StrategyEvolutionStore 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from core.cognitive_iterator import StrategyEvolutionStore

        store = StrategyEvolutionStore(db_path=str(tmp_path / "se.db"))
        store.save("short", 0.3, 0.7, 0.0, 10, 0.85)

        export_path = tmp_path / "se.json"
        count = store.export_to_json(str(export_path))
        assert count == 1

        store2 = StrategyEvolutionStore(db_path=str(tmp_path / "se2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1


class TestConclusionStoreExportImport:
    """测试 ConclusionStore 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from core.conflict_resolver import ConclusionStore, Conclusion

        store = ConclusionStore(db_path=str(tmp_path / "c.db"))
        c = Conclusion(
            conclusion_id="c1",
            content="测试结论",
            confidence=0.9,
            applicable_conditions=[],
            historical_cases=[],
            status="active",
            created_at=1700000000.0,
            source="test",
        )
        store.save(c)

        export_path = tmp_path / "conclusions.json"
        count = store.export_to_json(str(export_path))
        assert count == 1

        store2 = ConclusionStore(db_path=str(tmp_path / "c2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1


class TestDataCacheExportImport:
    """测试 DataCache 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from data.collector_cache import DataCache

        store = DataCache(cache_db_path=str(tmp_path / "dc.db"))
        store.set("akshare", "get_price", {"code": "600519"}, {"price": 100})

        export_path = tmp_path / "dc.json"
        count = store.export_to_json(str(export_path))
        assert count == 1

        store2 = DataCache(cache_db_path=str(tmp_path / "dc2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1


class TestLLMCacheExportImport:
    """测试 LLMCache 导出导入。"""

    def test_export_import_roundtrip(self, tmp_path):
        from core.llm_provider import LLMCache

        store = LLMCache(cache_db_path=str(tmp_path / "lc.db"))
        store.set([{"role": "user", "content": "hi"}], "kimi", "hello")

        export_path = tmp_path / "lc.json"
        count = store.export_to_json(str(export_path))
        assert count == 1

        store2 = LLMCache(cache_db_path=str(tmp_path / "lc2.db"))
        imported = store2.import_from_json(str(export_path))
        assert imported == 1
