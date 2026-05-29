"""认知迭代引擎集成测试。

测试覆盖：
1. VerificationLinker —— 验证关联
2. ModelEvolver —— 思维模式进化
3. ConfidenceCalibrator —— 置信度校准
4. StrategyOptimizer —— 策略优化
5. ConflictContextInjector —— 冲突上下文注入
6. CognitiveIterator —— 端到端迭代闭环
"""

import json
import sys
import time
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
    sys.modules["sentence_transformers"] = MagicMock()
    sys.modules["sentence_transformers"].SentenceTransformer = mock_st

    # Mock chromadb
    sys.modules["chromadb"] = MagicMock()
    sys.modules["chromadb.config"] = MagicMock()


_do_patches()

# Now safe to import
from core.cognitive_iterator import (
    CognitiveIterationError,
    CognitiveIterator,
    ConfidenceCalibrator,
    ConflictContextInjector,
    IterationLogStore,
    ModelEvolver,
    ModelEvolutionRecord,
    StrategyEvolutionStore,
    StrategyOptimizer,
    VerificationLinkage,
    VerificationLinker,
)
from core.verification import (
    Direction,
    DirectionPrediction,
    VerificationResult,
    VerificationStatus,
    VerificationStore,
)
from knowledge.thinking_models import ThinkingModel, ThinkingModelStore


# ============ Fixtures ============


@pytest.fixture
def tmp_log_store(tmp_path):
    """提供临时迭代日志存储。"""
    return IterationLogStore(db_path=str(tmp_path / "iteration_log.db"))


@pytest.fixture
def tmp_strategy_store(tmp_path):
    """提供临时策略进化存储。"""
    return StrategyEvolutionStore(db_path=str(tmp_path / "strategy_evolution.db"))


@pytest.fixture
def tmp_verification_store(tmp_path):
    """提供临时验证存储。"""
    return VerificationStore(db_path=str(tmp_path / "verification.db"))


@pytest.fixture
def mock_thinking_model():
    """提供 mock 思维模式。"""
    return ThinkingModel(
        name="测试模式",
        definition="这是一个测试思维模式",
        applicable_conditions=["条件1", "条件2"],
        historical_cases=[],
        version=1,
        status="active",
        confidence=0.5,
    )


@pytest.fixture
def mock_linkage():
    """提供 mock 验证关联。"""
    return VerificationLinkage(
        result_id="r_001",
        event_text="央行降准",
        predicted_direction="bullish",
        actual_direction="bullish",
        status="correct",
        time_horizon="short",
        stock_code="600519",
        predicted_sectors=["金融", "消费"],
        thinking_models=["测试模式"],
        actual_return=0.05,
    )


# ============ Layer 1: 数据存储测试 ============


class TestIterationLogStore:
    """测试迭代日志存储。"""

    def test_log_and_get_history(self, tmp_log_store):
        tmp_log_store.log("model_evolution", "model_a", "0.5", "0.6", "测试")
        history = tmp_log_store.get_history(target_id="model_a")
        assert len(history) == 1
        assert history[0]["iteration_type"] == "model_evolution"

    def test_get_history_by_type(self, tmp_log_store):
        tmp_log_store.log("model_evolution", "m1")
        tmp_log_store.log("strategy_optimization", "s1")
        history = tmp_log_store.get_history(iteration_type="model_evolution")
        assert len(history) == 1

    def test_clear_old_logs(self, tmp_log_store):
        tmp_log_store.log("test", "t1")
        # 不清理最近的日志
        assert tmp_log_store.clear_old_logs(days=90) == 0


class TestStrategyEvolutionStore:
    """测试策略进化存储。"""

    def test_save_and_get_latest(self, tmp_strategy_store):
        tmp_strategy_store.save("short", 0.3, 0.7, 0.0, 50, 0.65)
        latest = tmp_strategy_store.get_latest("short")
        assert latest is not None
        assert latest["macro_weight"] == 0.3
        assert latest["accuracy"] == 0.65

    def test_get_history(self, tmp_strategy_store):
        tmp_strategy_store.save("short", 0.3, 0.7, 0.0, 50, 0.65)
        tmp_strategy_store.save("short", 0.35, 0.65, 0.0, 60, 0.68)
        history = tmp_strategy_store.get_history("short")
        assert len(history) == 2


# ============ Layer 2: 子系统单元测试 ============


class TestVerificationLinker:
    """测试验证关联器。"""

    def test_link_success(self, tmp_verification_store, tmp_path):
        # 准备验证记录
        pred = DirectionPrediction(
            direction=Direction.BULLISH, confidence=0.8, time_horizon="short"
        )
        vresult = VerificationResult(
            status=VerificationStatus.CORRECT,
            predicted_direction=Direction.BULLISH,
            actual_direction=Direction.BULLISH,
            actual_return=0.05,
        )
        tmp_verification_store.save(
            "r_001", "央行降准", {"direction": "bullish"}, vresult
        )

        linker = VerificationLinker(verification_store=tmp_verification_store)
        linkage = linker.link("r_001")

        assert linkage is not None
        assert linkage.result_id == "r_001"
        assert linkage.status == "correct"
        assert linkage.predicted_direction == "bullish"

    def test_link_not_found(self, tmp_verification_store):
        linker = VerificationLinker(verification_store=tmp_verification_store)
        assert linker.link("non_existent") is None


class TestModelEvolver:
    """测试思维模式进化器。"""

    def test_evolve_correct_boosts_confidence(self, mock_thinking_model, mock_linkage, tmp_log_store):
        mock_store = MagicMock()
        mock_store.find_active.return_value = mock_thinking_model
        mock_store.get_next_version.return_value = 2

        evolver = ModelEvolver(
            thinking_model_store=mock_store,
            iteration_log=tmp_log_store,
        )
        evolver.learning_rate = 0.5  # 提高学习率便于测试

        records = evolver.evolve(mock_linkage)

        assert len(records) == 1
        record = records[0]
        assert record.model_name == "测试模式"
        # 验证正确 + 经验准确率 1.0 → confidence 应该上升
        assert record.new_confidence > record.old_confidence
        assert record.new_status == "active"
        mock_store.save.assert_called_once()

    def test_evolve_incorrect_lowers_confidence(self, mock_thinking_model, tmp_log_store):
        mock_linkage = VerificationLinkage(
            result_id="r_002",
            event_text="利空",
            predicted_direction="bullish",
            actual_direction="bearish",
            status="incorrect",
            time_horizon="short",
            stock_code="",
            predicted_sectors=[],
            thinking_models=["测试模式"],
            actual_return=-0.05,
        )

        mock_store = MagicMock()
        mock_store.find_active.return_value = mock_thinking_model
        mock_store.get_next_version.return_value = 2

        evolver = ModelEvolver(
            thinking_model_store=mock_store,
            iteration_log=tmp_log_store,
        )
        evolver.learning_rate = 0.5

        records = evolver.evolve(mock_linkage)

        assert len(records) == 1
        record = records[0]
        # 验证错误 → confidence 应该下降
        assert record.new_confidence < record.old_confidence

    def test_evolve_suspend_threshold(self, mock_thinking_model, tmp_log_store):
        mock_thinking_model.confidence = 0.32
        mock_linkage = VerificationLinkage(
            result_id="r_003",
            event_text="利空",
            predicted_direction="bullish",
            actual_direction="bearish",
            status="incorrect",
            time_horizon="short",
            stock_code="",
            predicted_sectors=[],
            thinking_models=["测试模式"],
            actual_return=-0.05,
        )

        mock_store = MagicMock()
        mock_store.find_active.return_value = mock_thinking_model
        mock_store.get_next_version.return_value = 2

        evolver = ModelEvolver(
            thinking_model_store=mock_store,
            iteration_log=tmp_log_store,
        )
        evolver.learning_rate = 0.5
        evolver.suspend_threshold = 0.3

        records = evolver.evolve(mock_linkage)

        assert len(records) == 1
        record = records[0]
        # confidence 低于阈值应该被挂起
        assert record.new_status == "suspended"

    def test_weighted_accuracy(self):
        cases = [
            {"status": "correct", "created_at": time.time()},
            {"status": "correct", "created_at": time.time() - 86400},
            {"status": "incorrect", "created_at": time.time()},
        ]
        acc = ModelEvolver._compute_weighted_accuracy(cases)
        assert 0.0 <= acc <= 1.0


class TestConfidenceCalibrator:
    """测试置信度校准器。"""

    def test_calibrate_with_no_data(self):
        calibrator = ConfidenceCalibrator()
        result = calibrator.calibrate(0.8, "short")
        # 无历史数据时，校准因子为 1.0，但结果会被限制在 [0.05, 0.99]
        assert 0.05 <= result <= 0.99

    def test_calibrate_limits(self, tmp_verification_store):
        # 准备足够的历史数据
        pred = DirectionPrediction(
            direction=Direction.BULLISH, confidence=0.8, time_horizon="short"
        )
        for i in range(10):
            vresult = VerificationResult(
                status=VerificationStatus.CORRECT if i < 8 else VerificationStatus.INCORRECT,
                predicted_direction=Direction.BULLISH,
                actual_direction=Direction.BULLISH if i < 8 else Direction.BEARISH,
            )
            tmp_verification_store.save(
                f"r_{i}", "测试", {"direction": "bullish", "time_horizon": "short"}, vresult
            )

        calibrator = ConfidenceCalibrator(verification_store=tmp_verification_store)
        result = calibrator.calibrate(0.8, "short")

        # 校准后的值应该在 [0.05, 0.99] 范围内
        assert 0.05 <= result <= 0.99


class TestStrategyOptimizer:
    """测试策略优化器。"""

    def test_optimize_sample_insufficient(self, tmp_verification_store, tmp_strategy_store):
        optimizer = StrategyOptimizer(
            verification_store=tmp_verification_store,
            strategy_store=tmp_strategy_store,
        )
        optimizer.min_samples = 100

        result = optimizer.optimize("short")
        assert result is None  # 样本不足

    def test_optimize_success(self, tmp_verification_store, tmp_strategy_store):
        # 准备足够的验证数据
        pred = DirectionPrediction(
            direction=Direction.BULLISH, confidence=0.8, time_horizon="short"
        )
        for i in range(30):
            vresult = VerificationResult(
                status=VerificationStatus.CORRECT if i < 10 else VerificationStatus.INCORRECT,
                predicted_direction=Direction.BULLISH,
                actual_direction=Direction.BULLISH if i < 10 else Direction.BEARISH,
            )
            tmp_verification_store.save(
                f"r_{i}", "测试", {"direction": "bullish", "time_horizon": "short"}, vresult
            )

        optimizer = StrategyOptimizer(
            verification_store=tmp_verification_store,
            strategy_store=tmp_strategy_store,
        )
        optimizer.min_samples = 30

        result = optimizer.optimize("short")

        # 准确率低于 0.5，应该触发优化
        assert result is not None
        assert "macro_weight" in result
        assert "technical_weight" in result


class TestConflictContextInjector:
    """测试冲突上下文注入器。"""

    def test_inject_no_resolver(self):
        injector = ConflictContextInjector(conflict_resolver=None)
        result = injector.inject("测试事件", "现有上下文")
        assert result == "现有上下文"

    def test_inject_with_relevant_conflicts(self):
        mock_resolver = MagicMock()
        mock_conclusion = MagicMock()
        mock_conclusion.content = "历史结论：央行降准通常利好市场"
        mock_resolver.load_history.return_value = [mock_conclusion]

        injector = ConflictContextInjector(conflict_resolver=mock_resolver)
        result = injector.inject("央行降准释放流动性", "")

        assert "历史冲突参考" in result
        assert "已废弃" in result

    def test_filter_relevant(self):
        injector = ConflictContextInjector()
        conclusions = []
        for i in range(5):
            c = MagicMock()
            c.content = f"结论{i}"
            conclusions.append(c)

        # 第一个结论包含"降准"关键词
        conclusions[0].content = "央行降准利好"

        result = injector._filter_relevant(conclusions, "央行降准", 3)
        assert len(result) >= 1


# ============ Layer 3: 端到端集成测试 ============


class TestCognitiveIterator:
    """测试认知迭代引擎端到端。"""

    def test_iterate_full_flow(self, tmp_path):
        """测试完整的分析→验证→迭代闭环。"""
        vstore = VerificationStore(db_path=str(tmp_path / "v.db"))
        log_store = IterationLogStore(db_path=str(tmp_path / "log.db"))

        # 准备验证记录
        pred = DirectionPrediction(
            direction=Direction.BULLISH, confidence=0.8, time_horizon="short"
        )
        vresult = VerificationResult(
            status=VerificationStatus.CORRECT,
            predicted_direction=Direction.BULLISH,
            actual_direction=Direction.BULLISH,
            actual_return=0.05,
        )
        vstore.save("r_001", "央行降准", {"direction": "bullish", "time_horizon": "short"}, vresult)

        # Mock 思维模式存储
        mock_model = ThinkingModel(
            name="流动性分析",
            definition="分析流动性对市场的影响",
            applicable_conditions=["降准", "降息"],
            historical_cases=[],
            version=1,
            status="active",
            confidence=0.5,
        )
        mock_thinking_store = MagicMock()
        mock_thinking_store.find_active.return_value = mock_model
        mock_thinking_store.get_next_version.return_value = 2

        # Mock result_store 返回包含思维模式的结果
        mock_result_store = MagicMock()
        mock_analysis = MagicMock()
        mock_analysis.thinking_models = [{"name": "流动性分析"}]
        mock_result_store.get.return_value = mock_analysis

        iterator = CognitiveIterator(
            verification_store=vstore,
            thinking_model_store=mock_thinking_store,
            result_store=mock_result_store,
        )
        iterator.enabled = True

        result = iterator.iterate("r_001")

        assert result["success"] is True
        assert result["result_id"] == "r_001"
        assert len(result["model_evolutions"]) == 1
        assert result["model_evolutions"][0]["model_name"] == "流动性分析"
        mock_thinking_store.save.assert_called_once()

    def test_iterate_disabled(self):
        iterator = CognitiveIterator()
        iterator.enabled = False
        result = iterator.iterate("r_001")
        assert result["enabled"] is False

    def test_batch_iterate(self, tmp_path):
        vstore = VerificationStore(db_path=str(tmp_path / "v.db"))

        # 准备多条验证记录（pending 状态才能被批量处理）
        for i in range(3):
            pred = DirectionPrediction(
                direction=Direction.BULLISH, confidence=0.8, time_horizon="short"
            )
            vresult = VerificationResult(
                status=VerificationStatus.PENDING,
                predicted_direction=Direction.BULLISH,
                actual_direction=Direction.UNKNOWN,
            )
            vstore.save(
                f"r_{i}", "测试", {"direction": "bullish", "time_horizon": "short"}, vresult
            )

        iterator = CognitiveIterator(verification_store=vstore)
        iterator.enabled = True

        result = iterator.batch_iterate(limit=10)

        assert result["success"] is True
        assert result["processed"] == 3

    def test_get_iteration_stats(self, tmp_path):
        log_store = IterationLogStore(db_path=str(tmp_path / "log.db"))

        iterator = CognitiveIterator()
        iterator.log_store = log_store
        iterator.log_store.log("model_evolution", "m1")
        iterator.log_store.log("model_evolution", "m2")
        iterator.log_store.log("strategy_optimization", "s1")

        stats = iterator.get_iteration_stats()

        assert stats["total_iterations"] == 3
        assert stats["type_distribution"]["model_evolution"] == 2
        assert stats["type_distribution"]["strategy_optimization"] == 1


# ============ Layer 4: Agent 集成测试 ============


class TestAgentCognitiveIntegration:
    """测试 Agent 与认知迭代引擎的集成。"""

    def test_verify_analysis_triggers_iteration(self, tmp_path):
        """测试验证后自动触发认知迭代。"""
        from core.agent import EventAnalysisAgent
        from data.result_store import AnalysisResult, ResultStore

        # 准备结果存储
        result_db = tmp_path / "results.db"
        result_store = ResultStore(db_path=str(result_db))

        # 保存一条分析结果
        analysis_result = AnalysisResult(
            result_id="r_test",
            event_text="央行降准",
            sentiment="利好",
            confidence=0.8,
            horizon="short",
            raw_result={
                "sentiment": "利好",
                "event_summary": "央行降准释放流动性",
                "impact": {"short_term": "短期上涨", "related_sectors": ["金融"]},
                "horizon": "short",
            },
        )
        result_store.save(analysis_result)

        # Mock Agent
        mock_llm = MagicMock()
        agent = EventAnalysisAgent(
            llm=mock_llm,
            result_store=result_store,
            use_result_cache=False,
        )

        # 执行验证
        result = agent.verify_analysis("r_test", "bullish", 0.05)

        assert result["success"] is True
        assert result["status"] == "correct"
        # 验证后应该触发认知迭代
        assert "cognitive_iteration" in result

    def test_manual_iteration(self, tmp_path):
        from core.agent import EventAnalysisAgent
        from data.result_store import AnalysisResult, ResultStore
        from core.verification import VerificationStore

        result_store = ResultStore(db_path=str(tmp_path / "results.db"))
        vstore = VerificationStore(db_path=str(tmp_path / "v.db"))

        # 保存分析结果和验证记录
        result_store.save(
            AnalysisResult(
                result_id="r_manual",
                event_text="测试",
                sentiment="中性",
                confidence=0.5,
                horizon="short",
                raw_result={
                    "sentiment": "中性",
                    "event_summary": "测试事件",
                    "horizon": "short",
                },
            )
        )

        pred = DirectionPrediction(
            direction=Direction.BULLISH, confidence=0.8, time_horizon="short"
        )
        vresult = VerificationResult(
            status=VerificationStatus.CORRECT,
            predicted_direction=Direction.BULLISH,
            actual_direction=Direction.BULLISH,
        )
        vstore.save("r_manual", "测试", {"direction": "bullish"}, vresult)

        mock_llm = MagicMock()
        agent = EventAnalysisAgent(
            llm=mock_llm,
            result_store=result_store,
            use_result_cache=False,
        )
        # 替换验证存储为临时存储
        agent._cognitive_iterator.linker.verification_store = vstore

        # 手动触发迭代
        result = agent.run_cognitive_iteration("r_manual")

        assert result["success"] is True

    def test_iteration_stats(self):
        from core.agent import EventAnalysisAgent
        mock_llm = MagicMock()
        agent = EventAnalysisAgent(llm=mock_llm, use_result_cache=False)

        stats = agent.get_cognitive_iteration_stats()
        assert "total_iterations" in stats or "error" in stats
