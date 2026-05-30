"""分析结果持久化存储模块。

将事件分析结果保存到 SQLite，支持历史追溯和统计分析。
"""

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class ResultStoreError(Exception):
    """结果存储异常。"""

    pass


class AnalysisResult:
    """分析结果实体。"""

    def __init__(
        self,
        result_id: str = "",
        event_text: str = "",
        sentiment: str = "",
        confidence: float = 0.0,
        horizon: str = "",
        stock_code: str = "",
        strategy: dict[str, Any] | None = None,
        logic: dict[str, str] | None = None,
        impact: dict[str, Any] | None = None,
        uncertainty: dict[str, Any] | None = None,
        thinking_models: list[dict[str, Any]] | None = None,
        raw_result: dict[str, Any] | None = None,
        elapsed_seconds: float = 0.0,
        created_at: float | None = None,
    ) -> None:
        self.result_id = result_id or f"r_{int(time.time() * 1000)}"
        self.event_text = event_text
        self.sentiment = sentiment
        self.confidence = confidence
        self.horizon = horizon
        self.stock_code = stock_code
        self.strategy = strategy or {}
        self.logic = logic or {}
        self.impact = impact or {}
        self.uncertainty = uncertainty or {}
        self.thinking_models = thinking_models or []
        self.raw_result = raw_result or {}
        self.elapsed_seconds = elapsed_seconds
        self.created_at = created_at or time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "event_text": self.event_text,
            "sentiment": self.sentiment,
            "confidence": self.confidence,
            "horizon": self.horizon,
            "stock_code": self.stock_code,
            "strategy": self.strategy,
            "logic": self.logic,
            "impact": self.impact,
            "uncertainty": self.uncertainty,
            "thinking_models": self.thinking_models,
            "elapsed_seconds": self.elapsed_seconds,
            "created_at": self.created_at,
        }


class ResultStore:
    """分析结果存储。

    使用 SQLite 持久化分析结果，支持查询和统计。
    """

    def __init__(self, db_path: str | None = None) -> None:
        """初始化存储。

        Args:
            db_path: 数据库路径，默认 ~/.cache/finsage/results.db。
        """
        if db_path is None:
            from config import settings
            db_path = settings.get_db_path("results.db")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        """初始化数据库表。"""
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_results (
                    result_id TEXT PRIMARY KEY,
                    event_text TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    horizon TEXT NOT NULL,
                    stock_code TEXT,
                    strategy TEXT,
                    logic TEXT,
                    impact TEXT,
                    uncertainty TEXT,
                    thinking_models TEXT,
                    raw_result TEXT,
                    elapsed_seconds REAL NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_sentiment ON analysis_results(sentiment)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_horizon ON analysis_results(horizon)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_stock ON analysis_results(stock_code)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_created ON analysis_results(created_at)
            """)
            conn.commit()

    def save(self, result: AnalysisResult) -> None:
        """保存分析结果。

        Args:
            result: 分析结果实体。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO analysis_results
                        (result_id, event_text, sentiment, confidence, horizon, stock_code,
                         strategy, logic, impact, uncertainty, thinking_models, raw_result,
                         elapsed_seconds, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            result.result_id,
                            result.event_text,
                            result.sentiment,
                            result.confidence,
                            result.horizon,
                            result.stock_code,
                            json.dumps(result.strategy, ensure_ascii=False),
                            json.dumps(result.logic, ensure_ascii=False),
                            json.dumps(result.impact, ensure_ascii=False),
                            json.dumps(result.uncertainty, ensure_ascii=False),
                            json.dumps(result.thinking_models, ensure_ascii=False),
                            json.dumps(result.raw_result, ensure_ascii=False),
                            result.elapsed_seconds,
                            result.created_at,
                        ),
                    )
                    conn.commit()
                    logger.debug(f"分析结果已保存: {result.result_id}")
            except Exception as e:
                logger.error(f"分析结果保存失败: {e}")
                raise ResultStoreError(f"保存失败: {e}")

    def get(self, result_id: str) -> AnalysisResult | None:
        """获取指定结果。

        Args:
            result_id: 结果 ID。

        Returns:
            分析结果实体，未找到返回 None。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    row = conn.execute(
                        "SELECT * FROM analysis_results WHERE result_id = ?",
                        (result_id,),
                    ).fetchone()
                    return self._row_to_result(row) if row else None
            except Exception as e:
                logger.warning(f"结果加载失败: {e}")
                return None

    def query(
        self,
        sentiment: str | None = None,
        horizon: str | None = None,
        stock_code: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AnalysisResult]:
        """查询分析结果。

        Args:
            sentiment: 情感过滤。
            horizon: 时间周期过滤。
            stock_code: 股票代码过滤。
            start_time: 开始时间戳。
            end_time: 结束时间戳。
            limit: 最大数量。
            offset: 偏移量。

        Returns:
            分析结果列表。
        """
        with self._lock:
            try:
                conditions = ["1=1"]
                params: list[Any] = []

                if sentiment:
                    conditions.append("sentiment = ?")
                    params.append(sentiment)
                if horizon:
                    conditions.append("horizon = ?")
                    params.append(horizon)
                if stock_code:
                    conditions.append("stock_code = ?")
                    params.append(stock_code)
                if start_time:
                    conditions.append("created_at >= ?")
                    params.append(start_time)
                if end_time:
                    conditions.append("created_at <= ?")
                    params.append(end_time)

                query = f"""
                    SELECT * FROM analysis_results
                    WHERE {' AND '.join(conditions)}
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                """
                params.extend([limit, offset])

                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute(query, params).fetchall()
                    return [self._row_to_result(row) for row in rows]
            except Exception as e:
                logger.error(f"查询失败: {e}")
                return []

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息。

        Returns:
            统计字典。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    total = conn.execute(
                        "SELECT COUNT(*) FROM analysis_results"
                    ).fetchone()[0]

                    sentiment_dist = conn.execute(
                        "SELECT sentiment, COUNT(*) FROM analysis_results GROUP BY sentiment"
                    ).fetchall()

                    horizon_dist = conn.execute(
                        "SELECT horizon, COUNT(*) FROM analysis_results GROUP BY horizon"
                    ).fetchall()

                    avg_confidence = conn.execute(
                        "SELECT AVG(confidence) FROM analysis_results"
                    ).fetchone()[0] or 0

                    avg_elapsed = conn.execute(
                        "SELECT AVG(elapsed_seconds) FROM analysis_results"
                    ).fetchone()[0] or 0

                    return {
                        "total_results": total,
                        "sentiment_distribution": {s: c for s, c in sentiment_dist},
                        "horizon_distribution": {h: c for h, c in horizon_dist},
                        "avg_confidence": round(avg_confidence, 4),
                        "avg_elapsed_seconds": round(avg_elapsed, 2),
                    }
            except Exception as e:
                logger.error(f"统计失败: {e}")
                return {"total_results": 0, "error": str(e)}

    @staticmethod
    def _row_to_result(row: sqlite3.Row) -> AnalysisResult:
        """将数据库行转为实体。"""
        return AnalysisResult(
            result_id=row["result_id"],
            event_text=row["event_text"],
            sentiment=row["sentiment"],
            confidence=row["confidence"],
            horizon=row["horizon"],
            stock_code=row["stock_code"] or "",
            strategy=json.loads(row["strategy"] or "{}"),
            logic=json.loads(row["logic"] or "{}"),
            impact=json.loads(row["impact"] or "{}"),
            uncertainty=json.loads(row["uncertainty"] or "{}"),
            thinking_models=json.loads(row["thinking_models"] or "[]"),
            raw_result=json.loads(row["raw_result"] or "{}"),
            elapsed_seconds=row["elapsed_seconds"],
            created_at=row["created_at"],
        )

    def clear(self) -> int:
        """清空存储。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute("DELETE FROM analysis_results")
                    conn.commit()
                    return cursor.rowcount
            except Exception as e:
                logger.error(f"清空失败: {e}")
                return 0

    def export_to_json(self, output_path: str) -> int:
        """导出所有记录到 JSON 文件。

        Args:
            output_path: 输出文件路径。

        Returns:
            导出的记录数。
        """
        records = self.query(limit=100000)
        data = [r.to_dict() for r in records]
        import json

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"ResultStore 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入记录。

        Args:
            input_path: 输入文件路径。

        Returns:
            导入的记录数。
        """
        import json

        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        for item in data:
            try:
                result = AnalysisResult(
                    result_id=item.get("result_id", ""),
                    event_text=item.get("event_text", ""),
                    sentiment=item.get("sentiment", "neutral"),
                    confidence=item.get("confidence", 0.0),
                    horizon=item.get("horizon", "unknown"),
                    stock_code=item.get("stock_code", ""),
                    strategy=item.get("strategy", {}),
                    logic=item.get("logic", {}),
                    impact=item.get("impact", {}),
                    uncertainty=item.get("uncertainty", {}),
                    thinking_models=item.get("thinking_models", []),
                    raw_result=item.get("raw_result", {}),
                    elapsed_seconds=item.get("elapsed_seconds", 0.0),
                    created_at=item.get("created_at", 0.0),
                )
                self.save(result)
                count += 1
            except Exception as e:
                logger.warning(f"导入记录失败: {e}")
        logger.info(f"ResultStore 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count
