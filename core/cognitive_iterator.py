"""认知迭代引擎 —— 实现"分析→验证→迭代→再分析"的闭环。

将验证结果回流到分析系统，使系统具备"越用越准"的能力。
包含五个子系统：
1. VerificationLinker —— 验证关联器
2. ModelEvolver —— 思维模式进化器
3. ConfidenceCalibrator —— 置信度校准器
4. StrategyOptimizer —— 策略优化器
5. ConflictContextInjector —— 冲突上下文注入器
"""

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from config import settings
from core.verification import Direction, VerificationStatus, VerificationStore
from utils.logger import get_logger

logger = get_logger()


class CognitiveIterationError(Exception):
    """认知迭代异常。"""

    pass


@dataclass
class VerificationLinkage:
    """验证关联图谱。"""

    result_id: str
    event_text: str
    predicted_direction: str
    actual_direction: str
    status: str
    time_horizon: str
    stock_code: str
    predicted_sectors: list[str]
    thinking_models: list[str] = field(default_factory=list)
    conclusion_id: str = ""
    actual_return: float = 0.0


@dataclass
class ModelEvolutionRecord:
    """思维模式进化记录。"""

    model_name: str
    old_confidence: float
    new_confidence: float
    old_status: str
    new_status: str
    case_added: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class IterationLogStore:
    """迭代日志存储。

    记录所有迭代操作，支持审计和回滚。
    """

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            from config import settings
            db_path = settings.get_db_path("iteration_log.db")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS iteration_logs (
                    log_id TEXT PRIMARY KEY,
                    iteration_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    old_value TEXT,
                    new_value TEXT,
                    reason TEXT,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_it_type ON iteration_logs(iteration_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_it_target ON iteration_logs(target_id)
            """)
            conn.commit()

    def log(
        self,
        iteration_type: str,
        target_id: str,
        old_value: str | None = None,
        new_value: str | None = None,
        reason: str = "",
    ) -> None:
        """记录迭代操作。"""
        log_id = f"i_{int(time.time() * 1000)}"
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT INTO iteration_logs
                        (log_id, iteration_type, target_id, old_value, new_value, reason, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            log_id,
                            iteration_type,
                            target_id,
                            old_value,
                            new_value,
                            reason,
                            time.time(),
                        ),
                    )
                    conn.commit()
            except Exception as e:
                logger.warning(f"迭代日志记录失败: {e}")

    def get_history(
        self,
        target_id: str | None = None,
        iteration_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """查询迭代历史。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    query = "SELECT * FROM iteration_logs WHERE 1=1"
                    params: list[Any] = []

                    if target_id:
                        query += " AND target_id = ?"
                        params.append(target_id)
                    if iteration_type:
                        query += " AND iteration_type = ?"
                        params.append(iteration_type)

                    query += " ORDER BY created_at DESC LIMIT ?"
                    params.append(limit)

                    rows = conn.execute(query, params).fetchall()
                    return [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"迭代历史查询失败: {e}")
                return []

    def clear_old_logs(self, days: int = 90) -> int:
        """清理过期日志。"""
        cutoff = time.time() - days * 86400
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute(
                        "DELETE FROM iteration_logs WHERE created_at < ?",
                        (cutoff,),
                    )
                    conn.commit()
                    return cursor.rowcount
            except Exception as e:
                logger.warning(f"日志清理失败: {e}")
                return 0

    def export_to_json(self, output_path: str) -> int:
        """导出所有迭代日志到 JSON 文件。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM iteration_logs").fetchall()
                    data = [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"导出迭代日志失败: {e}")
                return 0
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"IterationLogStore 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入迭代日志。"""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    for item in data:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO iteration_logs
                            (log_id, iteration_type, target_id, old_value, new_value, reason, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                item.get("log_id", ""),
                                item.get("iteration_type", ""),
                                item.get("target_id", ""),
                                item.get("old_value"),
                                item.get("new_value"),
                                item.get("reason", ""),
                                item.get("created_at", 0.0),
                            ),
                        )
                        count += 1
                    conn.commit()
            except Exception as e:
                logger.warning(f"导入迭代日志失败: {e}")
        logger.info(f"IterationLogStore 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count


class StrategyEvolutionStore:
    """策略进化存储。

    保存优化后的策略权重，支持历史追溯。
    """

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            from config import settings
            db_path = settings.get_db_path("strategy_evolution.db")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS strategy_evolution (
                    evolution_id TEXT PRIMARY KEY,
                    horizon TEXT NOT NULL,
                    macro_weight REAL NOT NULL,
                    technical_weight REAL NOT NULL,
                    alternative_weight REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    accuracy REAL NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_se_horizon ON strategy_evolution(horizon)
            """)
            conn.commit()

    def save(
        self,
        horizon: str,
        macro_weight: float,
        technical_weight: float,
        alternative_weight: float,
        sample_count: int,
        accuracy: float,
    ) -> None:
        """保存策略进化记录。"""
        evolution_id = f"se_{int(time.time() * 1000)}"
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT INTO strategy_evolution
                        (evolution_id, horizon, macro_weight, technical_weight,
                         alternative_weight, sample_count, accuracy, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            evolution_id,
                            horizon,
                            macro_weight,
                            technical_weight,
                            alternative_weight,
                            sample_count,
                            accuracy,
                            time.time(),
                        ),
                    )
                    conn.commit()
            except Exception as e:
                logger.warning(f"策略进化保存失败: {e}")

    def get_latest(self, horizon: str) -> dict[str, Any] | None:
        """获取指定周期的最新策略。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    row = conn.execute(
                        """
                        SELECT * FROM strategy_evolution
                        WHERE horizon = ?
                        ORDER BY created_at DESC
                        LIMIT 1
                        """,
                        (horizon,),
                    ).fetchone()
                    return dict(row) if row else None
            except Exception as e:
                logger.warning(f"策略查询失败: {e}")
                return None

    def get_history(self, horizon: str, limit: int = 10) -> list[dict[str, Any]]:
        """获取策略变更历史。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute(
                        """
                        SELECT * FROM strategy_evolution
                        WHERE horizon = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                        """,
                        (horizon, limit),
                    ).fetchall()
                    return [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"策略历史查询失败: {e}")
                return []

    def export_to_json(self, output_path: str) -> int:
        """导出所有策略进化记录到 JSON 文件。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM strategy_evolution").fetchall()
                    data = [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"导出策略进化记录失败: {e}")
                return 0
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"StrategyEvolutionStore 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入策略进化记录。"""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    for item in data:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO strategy_evolution
                            (evolution_id, horizon, macro_weight, technical_weight, alternative_weight,
                             sample_count, accuracy, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                item.get("evolution_id", ""),
                                item.get("horizon", ""),
                                item.get("macro_weight", 0.0),
                                item.get("technical_weight", 0.0),
                                item.get("alternative_weight", 0.0),
                                item.get("sample_count", 0),
                                item.get("accuracy", 0.0),
                                item.get("created_at", 0.0),
                            ),
                        )
                        count += 1
                    conn.commit()
            except Exception as e:
                logger.warning(f"导入策略进化记录失败: {e}")
        logger.info(f"StrategyEvolutionStore 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count


class VerificationLinker:
    """验证关联器。

    将验证记录关联到思维模式、结论和策略。
    """

    def __init__(
        self,
        result_store=None,
        verification_store: VerificationStore | None = None,
    ) -> None:
        self.result_store = result_store
        self.verification_store = verification_store or VerificationStore()

    def link(self, result_id: str) -> VerificationLinkage | None:
        """建立验证关联。

        Args:
            result_id: 分析结果 ID。

        Returns:
            关联图谱，失败返回 None。
        """
        try:
            # 获取验证记录
            vrecord = self.verification_store.get_by_result(result_id)
            if not vrecord:
                logger.debug(f"未找到验证记录: {result_id}")
                return None

            # 获取原始分析结果
            analysis_result = None
            if self.result_store:
                analysis_result = self.result_store.get(result_id)

            # 提取思维模式名称列表
            thinking_models = []
            if analysis_result and analysis_result.thinking_models:
                for tm in analysis_result.thinking_models:
                    if isinstance(tm, dict):
                        thinking_models.append(tm.get("name", ""))
                    elif isinstance(tm, str):
                        thinking_models.append(tm)

            # 解析预测板块
            sectors = []
            try:
                sectors_raw = vrecord.get("predicted_sectors", "[]")
                if isinstance(sectors_raw, str):
                    sectors = json.loads(sectors_raw)
                elif isinstance(sectors_raw, list):
                    sectors = sectors_raw
            except Exception:
                pass

            return VerificationLinkage(
                result_id=result_id,
                event_text=vrecord.get("event_text", ""),
                predicted_direction=vrecord.get("predicted_direction", "unknown"),
                actual_direction=vrecord.get("actual_direction", "unknown"),
                status=vrecord.get("verification_status", "pending"),
                time_horizon=vrecord.get("time_horizon", "unknown"),
                stock_code=vrecord.get("stock_code", ""),
                predicted_sectors=sectors,
                thinking_models=thinking_models,
                actual_return=vrecord.get("actual_return", 0.0) or 0.0,
            )
        except Exception as e:
            logger.warning(f"验证关联失败: {e}")
            return None


class ModelEvolver:
    """思维模式进化器。

    根据验证结果更新思维模式的 historical_cases 和 confidence。
    """

    def __init__(
        self,
        thinking_model_store=None,
        iteration_log: IterationLogStore | None = None,
    ) -> None:
        self.thinking_store = thinking_model_store
        self.log_store = iteration_log or IterationLogStore()
        self.learning_rate = settings.get("cognitive_iteration.learning_rate", 0.1)
        self.max_cases = settings.get("cognitive_iteration.max_historical_cases", 20)
        self.suspend_threshold = settings.get(
            "cognitive_iteration.model_suspend_threshold", 0.3
        )

    def evolve(
        self,
        linkage: VerificationLinkage,
    ) -> list[ModelEvolutionRecord]:
        """根据验证关联进化思维模式。

        Args:
            linkage: 验证关联图谱。

        Returns:
            进化记录列表。
        """
        if not self.thinking_store:
            return []

        records = []
        for model_name in linkage.thinking_models:
            if not model_name:
                continue
            record = self._evolve_single_model(model_name, linkage)
            if record:
                records.append(record)

        return records

    def _evolve_single_model(
        self,
        model_name: str,
        linkage: VerificationLinkage,
    ) -> ModelEvolutionRecord | None:
        """进化单个思维模式。"""
        try:
            # 查找当前激活的思维模式
            model = self.thinking_store.find_active(model_name)
            if not model:
                logger.debug(f"思维模式不存在: {model_name}")
                return None

            old_confidence = getattr(model, "confidence", 0.5)
            old_status = model.status

            # 构建历史案例
            case = {
                "result_id": linkage.result_id,
                "event_text": linkage.event_text[:200],
                "predicted_direction": linkage.predicted_direction,
                "actual_direction": linkage.actual_direction,
                "status": linkage.status,
                "actual_return": linkage.actual_return,
                "time_horizon": linkage.time_horizon,
                "created_at": time.time(),
            }

            # 添加到 historical_cases（保留最近 N 条）
            model.historical_cases.append(case)
            if len(model.historical_cases) > self.max_cases:
                model.historical_cases = model.historical_cases[-self.max_cases :]

            # 计算经验准确率（最近案例，时间衰减加权）
            empirical_accuracy = self._compute_weighted_accuracy(model.historical_cases)

            # 更新 confidence（指数平滑）
            new_confidence = (
                old_confidence * (1 - self.learning_rate)
                + empirical_accuracy * self.learning_rate
            )
            new_confidence = max(0.0, min(1.0, new_confidence))
            model.confidence = new_confidence

            # 状态迁移
            new_status = old_status
            if new_confidence < self.suspend_threshold and old_status == "active":
                new_status = "suspended"
                model.status = "suspended"
                logger.warning(
                    f"思维模式挂起: {model_name} (confidence={new_confidence:.2f})"
                )
            elif (
                new_confidence >= self.suspend_threshold + 0.1
                and old_status == "suspended"
            ):
                new_status = "active"
                model.status = "active"
                logger.info(f"思维模式恢复: {model_name} (confidence={new_confidence:.2f})")

            # 保存更新后的思维模式（新版本）
            model.version = self.thinking_store.get_next_version(model_name)
            self.thinking_store.save(model)

            # 记录日志
            reason = (
                f"验证结果: {linkage.status}, 经验准确率: {empirical_accuracy:.2f}, "
                f"confidence: {old_confidence:.2f} -> {new_confidence:.2f}"
            )
            self.log_store.log(
                iteration_type="model_evolution",
                target_id=model_name,
                old_value=json.dumps(
                    {"confidence": old_confidence, "status": old_status}
                ),
                new_value=json.dumps(
                    {"confidence": new_confidence, "status": new_status}
                ),
                reason=reason,
            )

            return ModelEvolutionRecord(
                model_name=model_name,
                old_confidence=old_confidence,
                new_confidence=new_confidence,
                old_status=old_status,
                new_status=new_status,
                case_added=case,
                reason=reason,
            )
        except Exception as e:
            logger.warning(f"思维模式进化失败 [{model_name}]: {e}")
            return None

    @staticmethod
    def _compute_weighted_accuracy(cases: list[dict[str, Any]]) -> float:
        """计算时间衰减加权的经验准确率。"""
        if not cases:
            return 0.5

        total_weight = 0.0
        weighted_correct = 0.0
        now = time.time()

        for case in cases:
            # 时间衰减：越近权重越高，半衰期 30 天
            age_days = (now - case.get("created_at", now)) / 86400
            weight = 0.5 ** (age_days / 30)
            total_weight += weight

            status = case.get("status", "")
            if status == "correct":
                weighted_correct += weight
            elif status == "partial":
                weighted_correct += weight * 0.5

        if total_weight == 0:
            return 0.5

        return weighted_correct / total_weight


class ConfidenceCalibrator:
    """置信度校准器。

    根据历史验证准确率校准分析输出的置信度。
    """

    def __init__(
        self,
        verification_store: VerificationStore | None = None,
        iteration_log: IterationLogStore | None = None,
    ) -> None:
        self.verification_store = verification_store or VerificationStore()
        self.log_store = iteration_log or IterationLogStore()
        self.min_samples = 5  # 最小样本数才启用校准

    def calibrate(
        self,
        raw_confidence: float,
        horizon: str,
        thinking_models: list[dict[str, Any]] | None = None,
        sector: str = "",
    ) -> float:
        """校准置信度。

        Args:
            raw_confidence: LLM 原始输出的置信度。
            horizon: 时间周期。
            thinking_models: 使用的思维模式列表。
            sector: 相关板块。

        Returns:
            校准后的置信度。
        """
        try:
            # 计算校准因子
            factor = self._compute_calibration_factor(
                horizon, thinking_models, sector
            )

            # 应用校准（限制范围避免过度修正）
            calibrated = raw_confidence * factor
            calibrated = max(0.05, min(0.99, calibrated))

            if abs(calibrated - raw_confidence) > 0.05:
                self.log_store.log(
                    iteration_type="confidence_calibration",
                    target_id=f"{horizon}_{sector}",
                    old_value=str(round(raw_confidence, 4)),
                    new_value=str(round(calibrated, 4)),
                    reason=f"校准因子: {factor:.2f}",
                )

            return calibrated
        except Exception as e:
            logger.warning(f"置信度校准失败: {e}")
            return raw_confidence

    def _compute_calibration_factor(
        self,
        horizon: str,
        thinking_models: list[dict[str, Any]] | None,
        sector: str,
    ) -> float:
        """计算校准因子。"""
        factors = []

        # 1. 时间周期准确率因子
        horizon_factor = self._get_horizon_factor(horizon)
        if horizon_factor is not None:
            factors.append(horizon_factor)

        # 2. 思维模式平均 confidence 因子
        if thinking_models:
            model_factor = self._get_model_factor(thinking_models)
            if model_factor is not None:
                factors.append(model_factor)

        # 3. 板块准确率因子（如有）
        if sector:
            sector_factor = self._get_sector_factor(sector)
            if sector_factor is not None:
                factors.append(sector_factor)

        if not factors:
            return 1.0

        # 加权平均：时间周期权重最高
        weights = [0.5, 0.3, 0.2][: len(factors)]
        weights = [w / sum(weights) for w in weights]

        avg_factor = sum(f * w for f, w in zip(factors, weights))

        # 限制校准因子范围
        return max(0.5, min(1.5, avg_factor))

    def _get_horizon_factor(self, horizon: str) -> float | None:
        """获取时间周期的校准因子。

        校准因子设计原则：
        - 准确率 = 0.5（随机猜测）→ factor = 1.0（不校准）
        - 准确率 > 0.5（优于随机）→ factor > 1.0（提升置信度）
        - 准确率 < 0.5（劣于随机）→ factor < 1.0（降低置信度）
        - factor 限制在 [0.5, 1.5] 避免过度修正
        """
        stats = self.verification_store.get_stats(time_horizon=horizon)
        total = stats.get("total", 0)
        if total < self.min_samples:
            return None

        accuracy = stats.get("accuracy", 0.5)
        # 以 0.5 为基准，准确率偏离越大，校准越强
        # accuracy=0.5 → factor=1.0
        # accuracy=0.8 → factor=1.15
        # accuracy=0.3 → factor=0.85
        factor = 1.0 + (accuracy - 0.5) * 0.5
        return max(0.5, min(1.5, factor))

    def _get_model_factor(
        self, thinking_models: list[dict[str, Any]]
    ) -> float | None:
        """获取思维模式的校准因子。"""
        confidences = []
        for tm in thinking_models:
            if isinstance(tm, dict):
                conf = tm.get("confidence", 0.5)
            else:
                conf = 0.5
            confidences.append(conf)

        if not confidences:
            return None

        avg_conf = sum(confidences) / len(confidences)
        # 思维模式 confidence 直接作为缩放因子
        return 0.5 + avg_conf

    def _get_sector_factor(self, sector: str) -> float | None:
        """获取板块的校准因子（简化实现，从验证记录统计）。"""
        # TODO: 当验证记录中增加 sector 字段后，可按板块统计
        return None


class StrategyOptimizer:
    """策略优化器。

    根据验证统计动态调整分析策略权重。
    """

    def __init__(
        self,
        verification_store: VerificationStore | None = None,
        strategy_store: StrategyEvolutionStore | None = None,
        iteration_log: IterationLogStore | None = None,
    ) -> None:
        self.verification_store = verification_store or VerificationStore()
        self.strategy_store = strategy_store or StrategyEvolutionStore()
        self.log_store = iteration_log or IterationLogStore()
        self.min_samples = settings.get(
            "cognitive_iteration.min_samples_for_optimization", 30
        )
        self.step = 0.05  # 权重调整步长

    def optimize(self, horizon: str) -> dict[str, Any] | None:
        """优化指定周期的策略权重。

        Args:
            horizon: 时间周期。

        Returns:
            优化后的策略，样本不足返回 None。
        """
        try:
            stats = self.verification_store.get_stats(time_horizon=horizon)
            total = stats.get("total", 0)
            if total < self.min_samples:
                logger.debug(
                    f"策略优化样本不足: {horizon} ({total}/{self.min_samples})"
                )
                return None

            # 获取当前策略（从最新进化记录或默认值）
            current = self.strategy_store.get_latest(horizon)
            if current:
                macro_w = current["macro_weight"]
                technical_w = current["technical_weight"]
                alternative_w = current["alternative_weight"]
            else:
                # 使用硬编码默认值
                from core.dynamic_analyzer import DynamicAnalyzer

                strategy = DynamicAnalyzer.get_strategy_by_horizon_str(horizon)
                if not strategy:
                    return None
                macro_w = strategy.macro_weight
                technical_w = strategy.technical_weight
                alternative_w = strategy.alternative_weight

            # 计算各维度的准确率（需要更细粒度的验证数据）
            # 简化：基于总体准确率调整
            accuracy = stats.get("accuracy", 0.5)

            # 如果准确率已经很高(>0.7)，不做大幅调整
            if accuracy > 0.7:
                logger.debug(f"策略准确率已足够高: {horizon}={accuracy:.2f}")
                return None

            # 简化策略：根据时间周期特性微调
            # 短期策略偏向技术面的验证数据较多时，提升技术权重
            # 这里使用启发式规则，未来可接入更细粒度的验证分类
            new_macro = macro_w
            new_technical = technical_w
            new_alternative = alternative_w

            if horizon == "short":
                # 短期：如果准确率低于 0.5，尝试提升技术权重
                if accuracy < 0.5:
                    new_technical = min(0.9, technical_w + self.step)
                    new_macro = max(0.05, 1.0 - new_technical - alternative_w)
            elif horizon == "long":
                # 长期：如果准确率低于 0.5，尝试提升宏观权重
                if accuracy < 0.5:
                    new_macro = min(0.9, macro_w + self.step)
                    new_technical = max(0.05, 1.0 - new_macro - alternative_w)
            else:
                # 中期：均衡调整
                if accuracy < 0.5:
                    # 向中间靠拢
                    new_macro = macro_w + (0.5 - macro_w) * 0.1
                    new_technical = technical_w + (0.5 - technical_w) * 0.1
                    new_alternative = max(0.0, 1.0 - new_macro - new_technical)

            # 归一化确保总和为 1.0
            total_w = new_macro + new_technical + new_alternative
            if total_w > 0:
                new_macro /= total_w
                new_technical /= total_w
                new_alternative /= total_w

            # 如果变化很小，不保存
            if (
                abs(new_macro - macro_w) < 0.01
                and abs(new_technical - technical_w) < 0.01
            ):
                return None

            # 保存进化记录
            self.strategy_store.save(
                horizon=horizon,
                macro_weight=new_macro,
                technical_weight=new_technical,
                alternative_weight=new_alternative,
                sample_count=total,
                accuracy=accuracy,
            )

            self.log_store.log(
                iteration_type="strategy_optimization",
                target_id=horizon,
                old_value=json.dumps(
                    {
                        "macro": round(macro_w, 2),
                        "technical": round(technical_w, 2),
                        "alternative": round(alternative_w, 2),
                    }
                ),
                new_value=json.dumps(
                    {
                        "macro": round(new_macro, 2),
                        "technical": round(new_technical, 2),
                        "alternative": round(new_alternative, 2),
                    }
                ),
                reason=f"准确率 {accuracy:.2f} (样本 {total})",
            )

            logger.info(
                f"策略优化完成: {horizon} "
                f"macro={new_macro:.2f} technical={new_technical:.2f} "
                f"alternative={new_alternative:.2f}"
            )

            return {
                "horizon": horizon,
                "macro_weight": new_macro,
                "technical_weight": new_technical,
                "alternative_weight": new_alternative,
                "sample_count": total,
                "accuracy": accuracy,
            }
        except Exception as e:
            logger.warning(f"策略优化失败 [{horizon}]: {e}")
            return None

    def get_optimized_strategy(self, horizon: str) -> dict[str, Any] | None:
        """获取优化后的策略（如有）。"""
        return self.strategy_store.get_latest(horizon)


class ConflictContextInjector:
    """冲突上下文注入器。

    在分析时将相关冲突历史注入 LLM prompt。
    """

    def __init__(
        self,
        conflict_resolver=None,
    ) -> None:
        self.conflict_resolver = conflict_resolver

    def inject(
        self,
        event_text: str,
        thinking_context: str = "",
        max_conflicts: int = 3,
    ) -> str:
        """注入冲突上下文。

        Args:
            event_text: 事件文本。
            thinking_context: 现有思维模式上下文。
            max_conflicts: 最多注入的冲突数量。

        Returns:
            增强后的上下文文本。
        """
        if not self.conflict_resolver:
            return thinking_context

        try:
            # 加载最近的相关冲突结论
            history = self.conflict_resolver.load_history(
                status="deprecated",
                limit=20,
            )

            if not history:
                return thinking_context

            # 简单相关性过滤：检查事件文本与结论内容的关键词重叠
            relevant = self._filter_relevant(history, event_text, max_conflicts)

            if not relevant:
                return thinking_context

            conflict_text = "\n\n【历史冲突参考】\n"
            for i, conclusion in enumerate(relevant, 1):
                conflict_text += (
                    f"{i}. 历史结论（已废弃）: {conclusion.content[:150]}...\n"
                    f"   原因: 与新分析存在冲突，请特别注意避免类似误判。\n"
                )

            conflict_text += (
                "\n提示：以上历史结论已被标记为废弃，"
                "分析时请结合最新信息，避免重复历史错误。\n"
            )

            return thinking_context + conflict_text
        except Exception as e:
            logger.warning(f"冲突上下文注入失败: {e}")
            return thinking_context

    def _filter_relevant(
        self,
        conclusions: list,
        event_text: str,
        max_results: int,
    ) -> list:
        """过滤与当前事件相关的冲突结论。"""
        # 简单实现：提取事件文本中的关键词（长度>2的词），匹配结论内容
        import re

        # 提取中文词汇
        words = set(re.findall(r"[\u4e00-\u9fff]{2,}", event_text))
        if len(words) < 3:
            return conclusions[:max_results]

        scored = []
        for conclusion in conclusions:
            content = getattr(conclusion, "content", "")
            content_words = set(re.findall(r"[\u4e00-\u9fff]{2,}", content))
            overlap = len(words & content_words)
            scored.append((conclusion, overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, s in scored if s > 0][:max_results]


class CognitiveIterator:
    """认知迭代引擎主类。

    协调各子系统，实现完整的认知迭代闭环。
    """

    def __init__(
        self,
        result_store=None,
        thinking_model_store=None,
        conflict_resolver=None,
        verification_store: VerificationStore | None = None,
    ) -> None:
        """初始化迭代引擎。

        Args:
            result_store: 分析结果存储实例。
            thinking_model_store: 思维模式存储实例。
            conflict_resolver: 冲突消解器实例。
            verification_store: 验证存储实例。
        """
        self.enabled = settings.get("cognitive_iteration.enabled", True)
        self.auto_iterate = settings.get(
            "cognitive_iteration.auto_iterate_on_verify", True
        )

        # 共享的日志存储
        self.log_store = IterationLogStore()

        # 各子系统
        self.linker = VerificationLinker(
            result_store=result_store,
            verification_store=verification_store,
        )
        self.model_evolver = ModelEvolver(
            thinking_model_store=thinking_model_store,
            iteration_log=self.log_store,
        )
        self.calibrator = ConfidenceCalibrator(
            verification_store=verification_store,
            iteration_log=self.log_store,
        )
        self.strategy_optimizer = StrategyOptimizer(
            verification_store=verification_store,
            iteration_log=self.log_store,
        )
        self.conflict_injector = ConflictContextInjector(
            conflict_resolver=conflict_resolver,
        )

        logger.info("认知迭代引擎初始化完成")

    def iterate(self, result_id: str) -> dict[str, Any]:
        """对单次验证结果执行认知迭代。

        Args:
            result_id: 分析结果 ID。

        Returns:
            迭代结果摘要。
        """
        if not self.enabled:
            return {"enabled": False}

        start_time = time.time()
        logger.info(f"开始认知迭代: {result_id}")

        try:
            # 1. 建立验证关联
            linkage = self.linker.link(result_id)
            if not linkage:
                return {"success": False, "error": "无法建立验证关联"}

            # 2. 进化思维模式
            evolution_records = self.model_evolver.evolve(linkage)

            # 3. 优化策略（异步/延迟触发，避免每次验证都触发）
            strategy_result = None
            if linkage.status in ("correct", "incorrect"):
                strategy_result = self.strategy_optimizer.optimize(
                    linkage.time_horizon
                )

            elapsed = time.time() - start_time
            logger.info(f"认知迭代完成: {result_id}, 耗时 {elapsed:.2f} 秒")

            return {
                "success": True,
                "result_id": result_id,
                "linkage": {
                    "thinking_models": linkage.thinking_models,
                    "status": linkage.status,
                    "horizon": linkage.time_horizon,
                },
                "model_evolutions": [
                    {
                        "model_name": r.model_name,
                        "old_confidence": r.old_confidence,
                        "new_confidence": r.new_confidence,
                        "old_status": r.old_status,
                        "new_status": r.new_status,
                    }
                    for r in evolution_records
                ],
                "strategy_optimized": strategy_result is not None,
                "strategy": strategy_result,
                "elapsed_seconds": round(elapsed, 2),
            }
        except Exception as e:
            logger.error(f"认知迭代失败: {e}")
            return {"success": False, "error": str(e)}

    def batch_iterate(self, limit: int = 100) -> dict[str, Any]:
        """批量迭代：扫描所有待处理的验证记录。

        Args:
            limit: 最大处理数量。

        Returns:
            批量迭代结果摘要。
        """
        if not self.enabled:
            return {"enabled": False}

        try:
            pending = self.linker.verification_store.get_pending_verifications(
                limit=limit
            )

            results = []
            for record in pending:
                result_id = record.get("result_id", "")
                if result_id:
                    result = self.iterate(result_id)
                    results.append(result)

            return {
                "success": True,
                "processed": len(results),
                "results": results,
            }
        except Exception as e:
            logger.error(f"批量认知迭代失败: {e}")
            return {"success": False, "error": str(e)}

    def get_iteration_stats(self) -> dict[str, Any]:
        """获取迭代统计信息。"""
        try:
            logs = self.log_store.get_history(limit=1000)
            type_counts = {}
            for log in logs:
                t = log.get("iteration_type", "unknown")
                type_counts[t] = type_counts.get(t, 0) + 1

            return {
                "total_iterations": len(logs),
                "type_distribution": type_counts,
                "recent_logs": logs[:10],
            }
        except Exception as e:
            return {"error": str(e)}
