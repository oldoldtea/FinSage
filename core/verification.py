"""结论验证层 —— 建立"预测 vs 实际"的闭环。

从分析结果中提取可验证的预测信号，与市场实际走势对比，
为认知迭代提供反馈数据。
"""

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class Direction(Enum):
    """预测方向。"""

    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"


class VerificationStatus(Enum):
    """验证状态。"""

    PENDING = "pending"      # 等待验证
    CORRECT = "correct"      # 预测正确
    INCORRECT = "incorrect"  # 预测错误
    TIMEOUT = "timeout"      # 验证超时
    PARTIAL = "partial"      # 部分正确


@dataclass
class DirectionPrediction:
    """方向预测信号。"""

    direction: Direction
    confidence: float  # 0-1
    time_horizon: str  # short/medium/long
    stock_code: str = ""
    sector: str = ""
    reasoning: str = ""


@dataclass
class SectorPrediction:
    """板块预测信号。"""

    sectors: list[str]
    time_horizon: str
    reasoning: str = ""


@dataclass
class VerificationResult:
    """验证结果。"""

    status: VerificationStatus
    predicted_direction: Direction
    actual_direction: Direction
    predicted_return: float = 0.0  # 预测涨跌幅（如分析中有）
    actual_return: float = 0.0     # 实际涨跌幅
    verification_date: float = field(default_factory=time.time)
    details: str = ""


class PredictionExtractor:
    """预测信号提取器。

    从分析结果中自动提取可验证的预测信号。
    """

    # 方向关键词模式：每个方向包含正向关键词和否定前缀
    # 用于更准确的语义判断
    DIRECTION_PATTERNS = {
        Direction.BULLISH: [
            "看涨", "买入", "上升", "上涨", "看多", "推荐", "积极",
            "利好", "走强", "突破", "反弹", "上攻", "拉升", "看好",
        ],
        Direction.BEARISH: [
            "看跌", "卖出", "下降", "下跌", "看空", "回避", "消极",
            "利空", "走弱", "跌破", "回调", "下挫", "跳水", "看淡",
        ],
        Direction.NEUTRAL: [
            "中性", "观望", "震荡", "持平", "暂无方向", "盘整",
            "横盘", "区间", "不明朗", "谨慎", "不确定",
        ],
    }

    # 否定前缀：用于检测反转语义
    NEGATION_PREFIXES = [
        "不", "非", "未", "无", "别", "勿", "莫", "否",
        "难以", "不会", "不能", "没有", "并非", "不是",
    ]

    SECTOR_PATTERNS = {
        "科技": ["科技", "半导体", "芯片", "AI", "人工智能", "计算机", "软件", "电子"],
        "金融": ["金融", "银行", "保险", "券商", "地产", "房地产", "信托"],
        "消费": ["消费", "白酒", "医药", "食品饮料", "零售", "家电", "汽车"],
        "能源": ["能源", "煤炭", "石油", "电力", "新能源", "光伏", "锂电"],
        "制造": ["制造", "机械", "军工", "航空", "船舶", "化工", "钢铁"],
        "周期": ["周期", "有色", "建材", "造纸", "纺织"],
    }

    def extract_direction(self, analysis_result: dict[str, Any] | None) -> DirectionPrediction | None:
        """从分析结果中提取方向预测。

        Args:
            analysis_result: 分析结果字典。

        Returns:
            方向预测信号，无法提取时返回 None。
        """
        if not analysis_result:
            return None

        # 从多个字段中提取文本
        texts = []

        # 1. 情感判断
        sentiment = analysis_result.get("sentiment", "")
        if sentiment:
            texts.append(sentiment)

        # 2. 事件摘要
        summary = analysis_result.get("event_summary", "")
        if summary:
            texts.append(summary)

        # 3. 影响推演
        impact = analysis_result.get("impact", {})
        if isinstance(impact, dict):
            texts.append(impact.get("short_term", ""))
            texts.append(impact.get("medium_term", ""))

        # 4. 逻辑拆解
        logic = analysis_result.get("logic", {})
        if isinstance(logic, dict):
            texts.append(logic.get("direct", ""))
            texts.append(logic.get("capital", ""))

        # 5. 原始文本
        raw = analysis_result.get("raw_text", "")
        if raw:
            texts.append(raw)

        combined_text = " ".join(texts)
        if not combined_text:
            return None

        # 统计各方向关键词出现次数（考虑否定前缀）
        direction_scores = {}
        negation_hits = 0
        for direction, keywords in self.DIRECTION_PATTERNS.items():
            score = 0
            for kw in keywords:
                # 查找所有匹配位置
                idx = combined_text.find(kw)
                while idx != -1:
                    # 检查前面是否有否定前缀（在关键词前 1-4 个字符范围内）
                    prefix_start = max(0, idx - 4)
                    prefix = combined_text[prefix_start:idx]
                    is_negated = any(prefix.endswith(np) for np in self.NEGATION_PREFIXES)
                    if is_negated:
                        score -= 1
                        negation_hits += 1
                    else:
                        score += 1
                    idx = combined_text.find(kw, idx + len(kw))
            direction_scores[direction] = score

        # 过滤掉负分（完全被否定的方向）
        for d in list(direction_scores):
            if direction_scores[d] < 0:
                direction_scores[d] = 0

        total_score = sum(direction_scores.values())
        if total_score == 0:
            return None

        best_direction = max(direction_scores, key=direction_scores.get)
        best_score = direction_scores[best_direction]

        # 置信度计算：考虑最佳得分占比、否定命中数和最低命中阈值
        if best_score == 0:
            return None

        # 基础置信度：最佳得分占总得分的比例
        base_confidence = best_score / total_score

        # 矛盾惩罚：如果多个方向都有显著得分，降低置信度
        significant_directions = sum(1 for s in direction_scores.values() if s >= 2)
        conflict_penalty = 0.2 * max(0, significant_directions - 1)

        # 否定惩罚：存在否定命中时降低置信度
        negation_penalty = 0.1 * negation_hits

        confidence = max(0.1, min(1.0, base_confidence - conflict_penalty - negation_penalty))

        # 如果置信度低于阈值，返回未知
        if confidence < 0.3:
            best_direction = Direction.UNKNOWN

        # 获取时间周期
        horizon = analysis_result.get("horizon", "unknown")

        return DirectionPrediction(
            direction=best_direction,
            confidence=confidence,
            time_horizon=horizon,
            reasoning=f"关键词匹配: {direction_scores}, 否定命中: {negation_hits}",
        )

    def extract_sectors(self, analysis_result: dict[str, Any] | None) -> SectorPrediction | None:
        """从分析结果中提取板块预测。

        Args:
            analysis_result: 分析结果字典。

        Returns:
            板块预测信号，无法提取时返回 None。
        """
        if not analysis_result:
            return None

        texts = []

        # 从影响推演中提取
        impact = analysis_result.get("impact", {})
        if isinstance(impact, dict):
            texts.append(impact.get("short_term", ""))
            texts.append(impact.get("medium_term", ""))
            related = impact.get("related_sectors", [])
            if related:
                return SectorPrediction(
                    sectors=related,
                    time_horizon=analysis_result.get("horizon", "unknown"),
                    reasoning="从 related_sectors 提取",
                )

        # 从逻辑拆解中提取
        logic = analysis_result.get("logic", {})
        if isinstance(logic, dict):
            texts.append(logic.get("direct", ""))
            texts.append(logic.get("indirect", ""))

        combined_text = " ".join(texts)
        if not combined_text:
            return None

        # 匹配板块关键词
        matched_sectors = []
        for sector_name, keywords in self.SECTOR_PATTERNS.items():
            if any(kw in combined_text for kw in keywords):
                matched_sectors.append(sector_name)

        if not matched_sectors:
            return None

        return SectorPrediction(
            sectors=matched_sectors,
            time_horizon=analysis_result.get("horizon", "unknown"),
            reasoning=f"关键词匹配: {matched_sectors}",
        )

    def extract_all(self, analysis_result: dict[str, Any] | None) -> dict[str, Any]:
        """提取所有可验证的预测信号。

        Args:
            analysis_result: 分析结果字典。

        Returns:
            包含 direction_prediction 和 sector_prediction 的字典。
        """
        if not analysis_result:
            return {"direction_prediction": None, "sector_prediction": None}

        direction = self.extract_direction(analysis_result)
        sectors = self.extract_sectors(analysis_result)

        return {
            "direction_prediction": {
                "direction": direction.direction.value if direction else "unknown",
                "confidence": direction.confidence if direction else 0.0,
                "time_horizon": direction.time_horizon if direction else "unknown",
                "reasoning": direction.reasoning if direction else "",
            } if direction else None,
            "sector_prediction": {
                "sectors": sectors.sectors if sectors else [],
                "time_horizon": sectors.time_horizon if sectors else "unknown",
                "reasoning": sectors.reasoning if sectors else "",
            } if sectors else None,
        }


class MarketVerifier:
    """市场验证器。

    将预测信号与市场实际走势对比，判定预测是否正确。
    当前使用简化规则（无实时行情接入时），可扩展为对接真实数据源。
    """

    # 验证阈值配置
    DIRECTION_THRESHOLD = 0.02  # 2% 涨跌幅作为方向判定阈值
    SECTOR_OUTPERFORM_THRESHOLD = 0.01  # 板块跑赢大盘 1%

    # 时间窗口（天）
    HORIZON_WINDOWS = {
        "short": 5,     # 短期 5 天
        "medium": 30,   # 中期 30 天（约1月）
        "long": 180,    # 长期 180 天（约6月）
        "unknown": 30,  # 默认 30 天
    }

    def __init__(self, data_collector=None) -> None:
        """初始化验证器。

        Args:
            data_collector: 数据采集器实例，用于获取实际行情。
        """
        self.collector = data_collector

    def _determine_status(
        self,
        predicted_direction: Direction,
        actual_direction: Direction,
    ) -> VerificationStatus:
        """统一判定预测状态。

        Args:
            predicted_direction: 预测方向。
            actual_direction: 实际方向。

        Returns:
            验证状态。
        """
        if predicted_direction == Direction.NEUTRAL:
            return (
                VerificationStatus.CORRECT
                if actual_direction == Direction.NEUTRAL
                else VerificationStatus.INCORRECT
            )
        if predicted_direction == actual_direction:
            return VerificationStatus.CORRECT
        if actual_direction == Direction.NEUTRAL:
            return VerificationStatus.PARTIAL
        return VerificationStatus.INCORRECT

    def _return_to_direction(self, actual_return: float) -> Direction:
        """将实际收益率转换为方向判定。

        使用 >= 和 <= 确保边界值（如恰好 2%）被正确归类。

        Args:
            actual_return: 实际收益率。

        Returns:
            方向枚举值。
        """
        if actual_return >= self.DIRECTION_THRESHOLD:
            return Direction.BULLISH
        if actual_return <= -self.DIRECTION_THRESHOLD:
            return Direction.BEARISH
        return Direction.NEUTRAL

    def verify_direction(
        self,
        prediction: DirectionPrediction,
        stock_code: str = "",
        actual_return: float | None = None,
    ) -> VerificationResult:
        """验证方向预测。

        Args:
            prediction: 方向预测信号。
            stock_code: 相关股票代码。
            actual_return: 实际收益率（如有数据源），为 None 时返回 pending。

        Returns:
            验证结果。
        """
        # 如果没有实际数据，返回 pending
        if actual_return is None:
            # 尝试从数据采集器获取
            if self.collector and stock_code:
                try:
                    window = self.HORIZON_WINDOWS.get(prediction.time_horizon, 30)
                    actual_return = self._fetch_return(stock_code, window)
                except Exception as e:
                    logger.warning(f"获取实际行情失败: {e}")
                    return VerificationResult(
                        status=VerificationStatus.PENDING,
                        predicted_direction=prediction.direction,
                        actual_direction=Direction.UNKNOWN,
                        details=f"等待验证，时间窗口: {prediction.time_horizon}",
                    )
            else:
                return VerificationResult(
                    status=VerificationStatus.PENDING,
                    predicted_direction=prediction.direction,
                    actual_direction=Direction.UNKNOWN,
                    details=f"等待验证，时间窗口: {prediction.time_horizon}",
                )

        # 根据实际收益率判定实际方向
        actual_direction = self._return_to_direction(actual_return)
        status = self._determine_status(prediction.direction, actual_direction)

        return VerificationResult(
            status=status,
            predicted_direction=prediction.direction,
            actual_direction=actual_direction,
            actual_return=actual_return,
            details=(
                f"预测: {prediction.direction.value}, "
                f"实际: {actual_direction.value}, "
                f"收益率: {actual_return:.2%}"
            ),
        )

    def verify_with_manual_input(
        self,
        prediction: DirectionPrediction,
        actual_direction: Direction,
        actual_return: float = 0.0,
    ) -> VerificationResult:
        """使用人工输入进行验证。

        Args:
            prediction: 方向预测信号。
            actual_direction: 实际方向（人工判定）。
            actual_return: 实际收益率。

        Returns:
            验证结果。
        """
        status = self._determine_status(prediction.direction, actual_direction)

        return VerificationResult(
            status=status,
            predicted_direction=prediction.direction,
            actual_direction=actual_direction,
            actual_return=actual_return,
            details=(
                f"预测: {prediction.direction.value}, "
                f"实际: {actual_direction.value}, "
                f"收益率: {actual_return:.2%} (人工验证)"
            ),
        )

    def _fetch_return(self, stock_code: str, days: int) -> float:
        """获取指定股票在指定天数内的收益率。

        使用 AkShare 获取历史行情数据计算收益率。

        Args:
            stock_code: 股票代码。
            days: 天数。

        Returns:
            收益率。

        Raises:
            NotImplementedError: 当数据源不可用时。
        """
        try:
            import akshare as ak

            # 获取历史行情（后复权，避免分红送股影响）
            pure_code = stock_code.split(".")[0] if "." in stock_code else stock_code
            df = ak.stock_zh_a_hist(
                symbol=pure_code,
                period="daily",
                start_date=(
                    __import__("datetime").datetime.now()
                    - __import__("datetime").timedelta(days=days + 30)
                ).strftime("%Y%m%d"),
                end_date=__import__("datetime").datetime.now().strftime("%Y%m%d"),
                adjust="qfq",
            )

            if df is None or df.empty or len(df) < 2:
                raise NotImplementedError(
                    f"无法获取 {stock_code} 的历史行情数据"
                )

            # 计算收益率：(最新收盘价 - 最早收盘价) / 最早收盘价
            start_price = float(df.iloc[0]["收盘"])
            end_price = float(df.iloc[-1]["收盘"])

            if start_price <= 0:
                raise NotImplementedError(f"无效的起始价格: {start_price}")

            return_rate = (end_price - start_price) / start_price
            logger.info(
                f"获取行情成功: {stock_code}, {days}天收益率: {return_rate:.2%}"
            )
            return return_rate

        except ImportError:
            raise NotImplementedError(
                "需要安装 akshare: pip install akshare"
            )
        except NotImplementedError:
            raise
        except Exception as e:
            logger.warning(f"获取历史行情失败: {e}")
            raise NotImplementedError(
                f"获取历史行情失败: {e}。请使用 verify_with_manual_input 进行人工验证。"
            )

    def get_verification_window_days(self, horizon: str) -> int:
        """获取验证时间窗口（天）。

        Args:
            horizon: 时间周期。

        Returns:
            天数。
        """
        return self.HORIZON_WINDOWS.get(horizon, 30)


class VerificationStore:
    """验证结果存储。

    将验证结果持久化到 SQLite，支持历史追溯和统计分析。
    """

    def __init__(self, db_path: str | None = None) -> None:
        """初始化存储。

        Args:
            db_path: 数据库路径，默认 ~/.cache/finsage/verification.db。
        """
        if db_path is None:
            from config import settings
            db_path = settings.get_db_path("verification.db")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        """初始化数据库表。"""
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS verification_records (
                    record_id TEXT PRIMARY KEY,
                    result_id TEXT NOT NULL,
                    event_text TEXT,
                    predicted_direction TEXT NOT NULL,
                    actual_direction TEXT,
                    verification_status TEXT NOT NULL,
                    actual_return REAL,
                    time_horizon TEXT,
                    stock_code TEXT,
                    predicted_sectors TEXT,
                    verification_date REAL,
                    details TEXT,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_vresult ON verification_records(result_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_vstatus ON verification_records(verification_status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_vhorizon ON verification_records(time_horizon)
            """)
            conn.commit()

    def save(self, result_id: str, event_text: str, prediction: dict[str, Any],
             verification: VerificationResult, stock_code: str = "",
             predicted_sectors: list[str] | None = None) -> None:
        """保存验证记录。

        Args:
            result_id: 分析结果 ID。
            event_text: 事件文本。
            prediction: 预测信号字典。
            verification: 验证结果。
            stock_code: 股票代码。
            predicted_sectors: 预测板块列表。
        """
        record_id = f"v_{int(time.time() * 1000)}"

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO verification_records
                        (record_id, result_id, event_text, predicted_direction,
                         actual_direction, verification_status, actual_return,
                         time_horizon, stock_code, predicted_sectors,
                         verification_date, details, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record_id,
                            result_id,
                            event_text,
                            prediction.get("direction", "unknown"),
                            verification.actual_direction.value,
                            verification.status.value,
                            verification.actual_return,
                            prediction.get("time_horizon", "unknown"),
                            stock_code,
                            json.dumps(predicted_sectors or [], ensure_ascii=False),
                            verification.verification_date,
                            verification.details,
                            time.time(),
                        ),
                    )
                    conn.commit()
                    logger.debug(f"验证记录已保存: {record_id}")
            except Exception as e:
                logger.error(f"验证记录保存失败: {e}")

    def get_by_result(self, result_id: str) -> dict[str, Any] | None:
        """按结果 ID 查询验证记录。

        Args:
            result_id: 分析结果 ID。

        Returns:
            验证记录字典，未找到返回 None。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    row = conn.execute(
                        "SELECT * FROM verification_records WHERE result_id = ?",
                        (result_id,),
                    ).fetchone()
                    return dict(row) if row else None
            except Exception as e:
                logger.warning(f"验证记录查询失败: {e}")
                return None

    def get_stats(self, time_horizon: str | None = None) -> dict[str, Any]:
        """获取验证统计信息。

        Args:
            time_horizon: 按时间周期过滤。

        Returns:
            统计字典。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    query = "SELECT * FROM verification_records WHERE 1=1"
                    params: list[Any] = []

                    if time_horizon:
                        query += " AND time_horizon = ?"
                        params.append(time_horizon)

                    rows = conn.execute(query, params).fetchall()

                    total = len(rows)
                    if total == 0:
                        return {"total": 0, "accuracy": 0.0}

                    # 使用列名访问，避免硬编码索引
                    correct = sum(1 for r in rows if r["verification_status"] == "correct")
                    incorrect = sum(1 for r in rows if r["verification_status"] == "incorrect")
                    partial = sum(1 for r in rows if r["verification_status"] == "partial")
                    pending = sum(1 for r in rows if r["verification_status"] == "pending")

                    # 计算平均实际收益率
                    returns = [r["actual_return"] for r in rows if r["actual_return"] is not None]
                    avg_return = sum(returns) / len(returns) if returns else 0.0

                    return {
                        "total": total,
                        "correct": correct,
                        "incorrect": incorrect,
                        "partial": partial,
                        "pending": pending,
                        "accuracy": correct / (correct + incorrect) if (correct + incorrect) > 0 else 0.0,
                        "avg_actual_return": round(avg_return, 4),
                    }
            except Exception as e:
                logger.error(f"验证统计失败: {e}")
                return {"total": 0, "error": str(e)}

    def get_pending_verifications(self, limit: int = 100) -> list[dict[str, Any]]:
        """获取待验证的记录列表。

        Args:
            limit: 最大数量。

        Returns:
            待验证记录列表。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute(
                        """
                        SELECT * FROM verification_records
                        WHERE verification_status = 'pending'
                        ORDER BY created_at DESC
                        LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                    return [dict(row) for row in rows]
            except Exception as e:
                logger.error(f"查询待验证记录失败: {e}")
                return []

    def update_verification(
        self,
        result_id: str,
        verification: VerificationResult,
    ) -> bool:
        """更新验证结果。

        Args:
            result_id: 分析结果 ID。
            verification: 新的验证结果。

        Returns:
            是否成功更新。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute(
                        """
                        UPDATE verification_records
                        SET actual_direction = ?,
                            verification_status = ?,
                            actual_return = ?,
                            verification_date = ?,
                            details = ?
                        WHERE result_id = ?
                        """,
                        (
                            verification.actual_direction.value,
                            verification.status.value,
                            verification.actual_return,
                            verification.verification_date,
                            verification.details,
                            result_id,
                        ),
                    )
                    conn.commit()
                    return cursor.rowcount > 0
            except Exception as e:
                logger.error(f"更新验证结果失败: {e}")
                return False

    def clear(self) -> int:
        """清空存储。

        Returns:
            删除的条目数。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute("DELETE FROM verification_records")
                    conn.commit()
                    return cursor.rowcount
            except Exception as e:
                logger.error(f"清空验证记录失败: {e}")
                return 0

    def export_to_json(self, output_path: str) -> int:
        """导出所有验证记录到 JSON 文件。

        Args:
            output_path: 输出文件路径。

        Returns:
            导出的记录数。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM verification_records").fetchall()
                    data = [dict(row) for row in rows]
            except Exception as e:
                logger.error(f"导出验证记录失败: {e}")
                return 0

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"VerificationStore 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入验证记录。

        Args:
            input_path: 输入文件路径。

        Returns:
            导入的记录数。
        """
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    for item in data:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO verification_records
                            (record_id, result_id, event_text, predicted_direction,
                             actual_direction, verification_status, actual_return,
                             time_horizon, stock_code, predicted_sectors,
                             verification_date, details, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                item.get("record_id", ""),
                                item.get("result_id", ""),
                                item.get("event_text", ""),
                                item.get("predicted_direction", ""),
                                item.get("actual_direction", ""),
                                item.get("verification_status", ""),
                                item.get("actual_return", 0.0),
                                item.get("time_horizon", ""),
                                item.get("stock_code", ""),
                                item.get("predicted_sectors", "[]"),
                                item.get("verification_date", 0.0),
                                item.get("details", ""),
                                item.get("created_at", 0.0),
                            ),
                        )
                        count += 1
                    conn.commit()
            except Exception as e:
                logger.error(f"导入验证记录失败: {e}")
        logger.info(f"VerificationStore 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count
