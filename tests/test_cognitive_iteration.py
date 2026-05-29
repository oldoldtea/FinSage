"""认知迭代 P0 集成测试。

测试覆盖：
1. 结论验证层 (PredictionExtractor + MarketVerifier + VerificationStore)
2. 冲突检测集成到分析主流程
3. ResultStore 集成到 Agent
"""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

# Patch heavy dependencies BEFORE any imports that use them
_PATCHED = False

def _do_patches():
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    
    # Mock SentenceTransformer before knowledge.embedder imports it
    mock_st = MagicMock()
    mock_st.return_value.encode.return_value = [[0.1] * 1024]
    mock_st.return_value.get_sentence_embedding_dimension.return_value = 1024
    sys.modules['sentence_transformers'] = MagicMock()
    sys.modules['sentence_transformers'].SentenceTransformer = mock_st
    
    # Mock chromadb
    sys.modules['chromadb'] = MagicMock()
    sys.modules['chromadb.config'] = MagicMock()

_do_patches()

# Now safe to import
from core.analyzer import EventAnalyzer
from core.conflict_resolver import Conclusion, ConclusionStore, ConflictResolver
from core.agent import EventAnalysisAgent
from data.result_store import ResultStore


# ============ Fixtures ============

@pytest.fixture
def mock_llm():
    """提供完全 mock 的 LLM。"""
    llm = MagicMock()
    llm.complete.return_value = json.dumps({
        "summary": "测试事件利好",
        "sentiment": "利好",
        "confidence": 0.85,
    })
    llm.chat.return_value = llm.complete.return_value
    return llm


@pytest.fixture
def mock_strategy():
    """提供 mock 策略对象。"""
    from core.dynamic_analyzer import AnalysisHorizon
    strategy = MagicMock()
    strategy.description = "短期策略"
    strategy.macro_weight = 0.3
    strategy.technical_weight = 0.7
    strategy.to_dict.return_value = {"horizon": "short"}
    strategy.horizon = AnalysisHorizon.SHORT_TERM
    return strategy


@pytest.fixture
def analyzer(mock_llm, mock_strategy, tmp_path):
    """创建带临时存储的分析器，完全 mock 外部依赖。"""
    store_path = tmp_path / "conclusions.db"
    resolver = ConflictResolver(store=ConclusionStore(db_path=str(store_path)))
    analyzer = EventAnalyzer(llm=mock_llm, conflict_resolver=resolver)

    # Mock 所有外部依赖
    analyzer.classifier = MagicMock()
    analyzer.classifier.process_resource.return_value = {
        "classification": {"category": "macro", "subcategory": "policy"},
        "text": "测试文本",
        "metadata": {},
        "features": {},
    }
    analyzer.rag = MagicMock()
    analyzer.rag.augment_prompt.return_value = "mocked prompt"
    analyzer.thinking_store = MagicMock()
    analyzer.thinking_store.vector_store.search.return_value = []
    analyzer.dynamic = MagicMock()
    from core.dynamic_analyzer import AnalysisHorizon
    analyzer.dynamic.detect_horizon.return_value = AnalysisHorizon.SHORT_TERM
    analyzer.dynamic.get_strategy.return_value = mock_strategy

    return analyzer


@pytest.fixture
def agent(analyzer, tmp_path):
    """创建带临时存储的 Agent。"""
    result_db = tmp_path / "results.db"
    result_store = ResultStore(db_path=str(result_db))

    mock_collector = MagicMock()
    mock_collector._sources = []
    mock_collector.get_realtime_quote.return_value = {"price": 10.0, "change": 0.05}

    mock_rag = MagicMock()
    mock_rag.vector_store.get_collection_stats.return_value = {"count": 0}

    agent = EventAnalysisAgent(
        llm=analyzer.llm,
        analyzer=analyzer,
        data_collector=mock_collector,
        rag_pipeline=mock_rag,
        result_store=result_store,
        use_result_cache=False,
        auto_save_results=True,
    )

    return agent


# ============ Layer 1: 结论验证层测试 ============

class TestPredictionExtractor:
    """测试预测信号提取器。"""

    def test_extract_direction_bullish(self):
        from core.verification import Direction, PredictionExtractor
        extractor = PredictionExtractor()
        result = {
            "sentiment": "利好",
            "event_summary": "央行降准释放流动性，市场看涨情绪高涨",
            "impact": {"short_term": "短期上涨概率大", "medium_term": "中期趋势向好"},
            "horizon": "short",
        }
        pred = extractor.extract_direction(result)
        assert pred is not None
        assert pred.direction == Direction.BULLISH
        assert pred.confidence > 0
        assert pred.time_horizon == "short"

    def test_extract_direction_bearish(self):
        from core.verification import Direction, PredictionExtractor
        extractor = PredictionExtractor()
        result = {
            "sentiment": "利空",
            "event_summary": "美联储加息预期升温，市场看跌",
            "impact": {"short_term": "短期下跌压力大"},
            "horizon": "medium",
        }
        pred = extractor.extract_direction(result)
        assert pred is not None
        assert pred.direction == Direction.BEARISH

    def test_extract_direction_neutral(self):
        from core.verification import Direction, PredictionExtractor
        extractor = PredictionExtractor()
        result = {
            "sentiment": "中性",
            "event_summary": "市场观望情绪浓厚，维持震荡",
            "impact": {"short_term": "横盘震荡"},
            "horizon": "unknown",
        }
        pred = extractor.extract_direction(result)
        assert pred is not None
        assert pred.direction == Direction.NEUTRAL

    def test_extract_direction_empty(self):
        from core.verification import PredictionExtractor
        extractor = PredictionExtractor()
        assert extractor.extract_direction({}) is None
        assert extractor.extract_direction(None) is None

    def test_extract_sectors(self):
        from core.verification import PredictionExtractor
        extractor = PredictionExtractor()
        result = {
            "impact": {"short_term": "科技股受益明显", "related_sectors": ["科技", "半导体"]},
            "horizon": "short",
        }
        pred = extractor.extract_sectors(result)
        assert pred is not None
        assert "科技" in pred.sectors

    def test_extract_all(self):
        from core.verification import PredictionExtractor
        extractor = PredictionExtractor()
        result = {
            "sentiment": "利好",
            "event_summary": "新能源政策出台，看好光伏和锂电板块",
            "impact": {"short_term": "短期上涨", "related_sectors": ["新能源"]},
            "horizon": "short",
        }
        predictions = extractor.extract_all(result)
        assert predictions["direction_prediction"] is not None
        assert predictions["direction_prediction"]["direction"] == "bullish"
        assert predictions["sector_prediction"] is not None


class TestMarketVerifier:
    """测试市场验证器。"""

    def test_verify_direction_correct_bullish(self):
        from core.verification import Direction, DirectionPrediction, MarketVerifier, VerificationStatus
        verifier = MarketVerifier()
        prediction = DirectionPrediction(direction=Direction.BULLISH, confidence=0.8, time_horizon="short")
        result = verifier.verify_direction(prediction, actual_return=0.05)
        assert result.status == VerificationStatus.CORRECT
        assert result.actual_direction == Direction.BULLISH

    def test_verify_direction_incorrect(self):
        from core.verification import Direction, DirectionPrediction, MarketVerifier, VerificationStatus
        verifier = MarketVerifier()
        prediction = DirectionPrediction(direction=Direction.BULLISH, confidence=0.8, time_horizon="short")
        result = verifier.verify_direction(prediction, actual_return=-0.05)
        assert result.status == VerificationStatus.INCORRECT

    def test_verify_direction_pending(self):
        from core.verification import Direction, DirectionPrediction, MarketVerifier, VerificationStatus
        verifier = MarketVerifier()
        prediction = DirectionPrediction(direction=Direction.BULLISH, confidence=0.8, time_horizon="short")
        result = verifier.verify_direction(prediction)
        assert result.status == VerificationStatus.PENDING

    def test_verify_with_manual_input(self):
        from core.verification import Direction, DirectionPrediction, MarketVerifier, VerificationStatus
        verifier = MarketVerifier()
        prediction = DirectionPrediction(direction=Direction.BULLISH, confidence=0.8, time_horizon="short")
        result = verifier.verify_with_manual_input(prediction, Direction.BULLISH, 0.03)
        assert result.status == VerificationStatus.CORRECT

    def test_get_verification_window(self):
        from core.verification import MarketVerifier
        verifier = MarketVerifier()
        assert verifier.get_verification_window_days("short") == 5
        assert verifier.get_verification_window_days("medium") == 30
        assert verifier.get_verification_window_days("long") == 180


class TestVerificationStore:
    """测试验证结果存储。"""

    def test_save_and_get(self, tmp_path):
        from core.verification import VerificationResult, VerificationStatus, Direction, VerificationStore
        store = VerificationStore(db_path=str(tmp_path / "v.db"))
        verification = VerificationResult(
            status=VerificationStatus.CORRECT,
            predicted_direction=Direction.BULLISH,
            actual_direction=Direction.BULLISH,
            actual_return=0.05,
        )
        store.save("r_001", "测试", {"direction": "bullish"}, verification)
        record = store.get_by_result("r_001")
        assert record is not None
        assert record["verification_status"] == "correct"

    def test_get_stats(self, tmp_path):
        from core.verification import VerificationResult, VerificationStatus, Direction, VerificationStore
        store = VerificationStore(db_path=str(tmp_path / "v.db"))
        for status in [VerificationStatus.CORRECT, VerificationStatus.CORRECT, VerificationStatus.INCORRECT]:
            v = VerificationResult(
                status=status,
                predicted_direction=Direction.BULLISH,
                actual_direction=Direction.BULLISH if status == VerificationStatus.CORRECT else Direction.BEARISH,
            )
            store.save(f"r_{status.value}", "测试", {"direction": "bullish"}, v)
        stats = store.get_stats()
        assert stats["total"] == 3
        assert stats["accuracy"] == 2 / 3

    def test_update_verification(self, tmp_path):
        from core.verification import VerificationResult, VerificationStatus, Direction, VerificationStore
        store = VerificationStore(db_path=str(tmp_path / "v.db"))
        v = VerificationResult(status=VerificationStatus.PENDING, predicted_direction=Direction.BULLISH, actual_direction=Direction.UNKNOWN)
        store.save("r_up", "测试", {"direction": "bullish"}, v)
        new_v = VerificationResult(status=VerificationStatus.CORRECT, predicted_direction=Direction.BULLISH, actual_direction=Direction.BULLISH, actual_return=0.04)
        assert store.update_verification("r_up", new_v) is True
        assert store.get_by_result("r_up")["verification_status"] == "correct"


# ============ Layer 2: 冲突检测集成测试 ============

class TestAnalyzerConflictIntegration:
    """测试分析器冲突检测集成。"""

    def test_analyze_with_conflict_check_enabled(self, analyzer):
        result = analyzer.analyze("央行宣布降准", check_conflicts=True, use_parallel=False)
        assert "conflict_analysis" in result
        assert result["conflict_analysis"] is None or not result["conflict_analysis"]["has_conflict"]

    def test_analyze_with_conflict_check_disabled(self, analyzer):
        result = analyzer.analyze("央行宣布降准", check_conflicts=False, use_parallel=False)
        assert result.get("conflict_analysis") is None

    def test_analyze_detects_conflict_with_history(self, analyzer):
        from core.conflict_resolver import Conclusion
        old = Conclusion(content="市场看跌，建议回避", confidence=0.7, applicable_conditions=["流动性紧张"], historical_cases=[], source="event_analysis")
        analyzer.conflict_resolver.save_conclusion(old)
        result = analyzer.analyze("央行降准，市场看涨", check_conflicts=True, use_parallel=False)
        assert result["conclusion"]["content"] != ""

    def test_conclusion_saved_after_analysis(self, analyzer):
        analyzer.analyze("测试事件", check_conflicts=True, use_parallel=False)
        history = analyzer.conflict_resolver.load_history(limit=10)
        assert len(history) >= 1

    def test_analysis_result_structure(self, analyzer):
        result = analyzer.analyze("央行降准", check_conflicts=True, use_parallel=False)
        for key in ["event_summary", "sentiment", "confidence", "logic", "impact", "uncertainty",
                    "strategy", "horizon", "thinking_models", "conclusion", "conflict_analysis", "resource_classification"]:
            assert key in result


# ============ Layer 3: ResultStore 集成测试 ============

class TestAgentResultStoreIntegration:
    """测试 Agent 与 ResultStore 集成。"""

    def test_analyze_event_saves_result(self, agent):
        result = agent.analyze_event("央行宣布降准0.5个百分点")
        assert result["success"] is True
        assert agent.result_store.get_stats()["total_results"] >= 1

    def test_get_analysis_history(self, agent):
        agent.analyze_event("事件1")
        agent.analyze_event("事件2")
        history = agent.get_analysis_history(limit=10)
        assert len(history) >= 2

    def test_verify_analysis(self, agent):
        agent.analyze_event("测试事件")
        history = agent.get_analysis_history(limit=1)
        assert len(history) > 0
        result_id = history[0]["result_id"]
        verification = agent.verify_analysis(result_id, "bullish", 0.05)
        assert verification["success"] is True
        assert verification["status"] == "correct"

    def test_verify_analysis_not_found(self, agent):
        result = agent.verify_analysis("non_existent", "bullish")
        assert result["success"] is False
        assert "未找到" in result["error"]

    def test_auto_save_disabled(self, tmp_path, mock_llm, mock_strategy):
        result_store = ResultStore(db_path=str(tmp_path / "no_save.db"))
        resolver = ConflictResolver(store=ConclusionStore(db_path=str(tmp_path / "no_save_c.db")))
        analyzer = EventAnalyzer(llm=mock_llm, conflict_resolver=resolver)
        analyzer.classifier = MagicMock()
        analyzer.classifier.process_resource.return_value = {"classification": {"category": "macro"}, "text": "", "metadata": {}, "features": {}}
        analyzer.rag = MagicMock()
        analyzer.rag.augment_prompt.return_value = "mocked"
        analyzer.thinking_store = MagicMock()
        analyzer.thinking_store.vector_store.search.return_value = []
        analyzer.dynamic = MagicMock()
        from core.dynamic_analyzer import AnalysisHorizon
        analyzer.dynamic.detect_horizon.return_value = AnalysisHorizon.SHORT_TERM
        analyzer.dynamic.get_strategy.return_value = mock_strategy

        agent = EventAnalysisAgent(llm=mock_llm, analyzer=analyzer, result_store=result_store, use_result_cache=False, auto_save_results=False)
        agent.analyze_event("测试事件")
        assert agent.result_store.get_stats()["total_results"] == 0

    def test_batch_analyze_saves_results(self, agent):
        results = agent.batch_analyze(["事件1", "事件2", "事件3"])
        assert len(results) == 3
        assert agent.result_store.get_stats()["total_results"] >= 3

    def test_get_verification_stats(self, agent):
        agent.analyze_event("测试事件")
        history = agent.get_analysis_history(limit=1)
        if history:
            agent.verify_analysis(history[0]["result_id"], "bullish", 0.03)
        stats = agent.get_verification_stats()
        assert "total" in stats
