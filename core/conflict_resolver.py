"""冲突检测与消解模块。

检测新旧结论之间的冲突，永不覆盖旧结论，标记 Deprecated，
保留历史案例，引入边界条件。
新增：结论持久化到 SQLite。
"""

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from core.llm_provider import BaseLLM, LLMFactory
from utils.logger import get_logger

logger = get_logger()


class ConflictResolutionError(Exception):
    """冲突消解异常。"""

    pass


class Conclusion:
    """结论实体。

    代表一次分析产生的结论，包含内容、置信度、适用条件和历史记录。
    """

    def __init__(
        self,
        content: str,
        confidence: float,
        applicable_conditions: list[str],
        historical_cases: list[dict[str, Any]],
        conclusion_id: str = "",
        status: str = "active",
        created_at: float | None = None,
        source: str = "",
    ) -> None:
        """初始化结论。

        Args:
            content: 结论内容。
            confidence: 置信度 (0-1)。
            applicable_conditions: 适用条件列表。
            historical_cases: 历史验证案例。
            conclusion_id: 结论唯一标识。
            status: 状态（active/deprecated/superseded）。
            created_at: 创建时间戳。
            source: 来源。
        """
        self.content = content
        self.confidence = confidence
        self.applicable_conditions = applicable_conditions
        self.historical_cases = historical_cases
        self.conclusion_id = conclusion_id or f"c_{int(time.time() * 1000)}"
        self.status = status
        self.created_at = created_at or time.time()
        self.source = source

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "conclusion_id": self.conclusion_id,
            "content": self.content,
            "confidence": self.confidence,
            "applicable_conditions": self.applicable_conditions,
            "historical_cases": self.historical_cases,
            "status": self.status,
            "created_at": self.created_at,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Conclusion":
        """从字典反序列化。"""
        return cls(
            content=data["content"],
            confidence=data.get("confidence", 0.5),
            applicable_conditions=data.get("applicable_conditions", []),
            historical_cases=data.get("historical_cases", []),
            conclusion_id=data.get("conclusion_id", ""),
            status=data.get("status", "active"),
            created_at=data.get("created_at"),
            source=data.get("source", ""),
        )


class ConflictDetector:
    """冲突检测器。

    基于 LLM 判断新旧结论是否存在冲突。
    """

    def __init__(self, llm: BaseLLM | None = None) -> None:
        """初始化检测器。

        Args:
            llm: LLM 实例。
        """
        self.llm = llm or LLMFactory.create()

    def detect(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
    ) -> dict[str, Any]:
        """检测两个结论是否冲突。

        Args:
            old_conclusion: 旧结论。
            new_conclusion: 新结论。

        Returns:
            检测结果，包含 is_conflict、type、reason、severity。
        """
        system_prompt = """你是一位金融分析冲突检测专家。

请判断以下两个结论是否存在冲突。冲突类型包括：
- direct: 直接矛盾（如"看涨" vs "看跌"）
- scope: 适用范围冲突（如"适用于科技股" vs "适用于全市场"）
- temporal: 时效性冲突（如"短期看涨" vs "长期看跌"，这不一定是真冲突）
- none: 无冲突

输出 JSON 格式：
{
  "is_conflict": true|false,
  "type": "direct|scope|temporal|none",
  "reason": "冲突原因",
  "severity": "high|medium|low"
}"""

        prompt = (
            f"旧结论（置信度: {old_conclusion.confidence}）:\n"
            f"{old_conclusion.content}\n\n"
            f"适用条件: {', '.join(old_conclusion.applicable_conditions)}\n\n"
            f"新结论（置信度: {new_conclusion.confidence}）:\n"
            f"{new_conclusion.content}\n\n"
            f"适用条件: {', '.join(new_conclusion.applicable_conditions)}\n\n"
            f"请判断是否存在冲突："
        )

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            parsed = self._parse_json_response(response)
            return {
                "is_conflict": parsed.get("is_conflict", False),
                "type": parsed.get("type", "none"),
                "reason": parsed.get("reason", ""),
                "severity": parsed.get("severity", "low"),
            }
        except Exception as e:
            logger.error(f"冲突检测失败: {e}")
            # 降级为关键词检测
            return self._keyword_detect(old_conclusion, new_conclusion)

    def _keyword_detect(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
    ) -> dict[str, Any]:
        """基于关键词的降级冲突检测。"""
        old_text = old_conclusion.content.lower()
        new_text = new_conclusion.content.lower()

        bullish = ["看涨", "买入", "上升", "上涨", "看多", "推荐"]
        bearish = ["看跌", "卖出", "下降", "下跌", "看空", "回避"]

        old_bullish = any(kw in old_text for kw in bullish)
        old_bearish = any(kw in old_text for kw in bearish)
        new_bullish = any(kw in new_text for kw in bullish)
        new_bearish = any(kw in new_text for kw in bearish)

        if (old_bullish and new_bearish) or (old_bearish and new_bullish):
            return {
                "is_conflict": True,
                "type": "direct",
                "reason": "方向性矛盾（关键词检测）",
                "severity": "high",
            }

        return {
            "is_conflict": False,
            "type": "none",
            "reason": "未检测到冲突",
            "severity": "low",
        }

    @staticmethod
    def _parse_json_response(response: str) -> dict[str, Any]:
        """解析 JSON 响应。"""
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        import re

        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        json_match = re.search(r"(\{.*\})", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        return {"raw_response": response}


class ConclusionStore:
    """结论持久化存储。

    使用 SQLite 保存结论历史，支持跨会话追溯。
    """

    def __init__(self, db_path: str | None = None) -> None:
        """初始化存储。

        Args:
            db_path: 数据库路径，默认 ~/.cache/finsage/conclusions.db。
        """
        if db_path is None:
            from config import settings
            db_path = settings.get_db_path("conclusions.db")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        """初始化数据库表结构。"""
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conclusions (
                    conclusion_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    applicable_conditions TEXT NOT NULL,
                    historical_cases TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    source TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_status ON conclusions(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_created ON conclusions(created_at)
            """)
            conn.commit()

    def save(self, conclusion: Conclusion) -> None:
        """保存结论。

        Args:
            conclusion: 结论实例。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO conclusions
                        (conclusion_id, content, confidence, applicable_conditions,
                         historical_cases, status, created_at, source)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            conclusion.conclusion_id,
                            conclusion.content,
                            conclusion.confidence,
                            json.dumps(conclusion.applicable_conditions, ensure_ascii=False),
                            json.dumps(conclusion.historical_cases, ensure_ascii=False),
                            conclusion.status,
                            conclusion.created_at,
                            conclusion.source,
                        ),
                    )
                    conn.commit()
                    logger.debug(f"结论已保存: {conclusion.conclusion_id}")
            except Exception as e:
                logger.warning(f"结论保存失败: {e}")

    def load(self, conclusion_id: str) -> Conclusion | None:
        """加载指定结论。

        Args:
            conclusion_id: 结论 ID。

        Returns:
            结论实例，未找到返回 None。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    row = conn.execute(
                        "SELECT * FROM conclusions WHERE conclusion_id = ?",
                        (conclusion_id,),
                    ).fetchone()

                    if row is None:
                        return None

                    return self._row_to_conclusion(row)
            except Exception as e:
                logger.warning(f"结论加载失败: {e}")
                return None

    def load_all(
        self,
        status: str | None = None,
        source: str | None = None,
        limit: int = 100,
    ) -> list[Conclusion]:
        """加载结论列表。

        Args:
            status: 按状态过滤。
            source: 按来源过滤。
            limit: 最大返回数量。

        Returns:
            结论列表。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    query = "SELECT * FROM conclusions WHERE 1=1"
                    params: list[Any] = []

                    if status:
                        query += " AND status = ?"
                        params.append(status)
                    if source:
                        query += " AND source = ?"
                        params.append(source)

                    query += " ORDER BY created_at DESC LIMIT ?"
                    params.append(limit)

                    rows = conn.execute(query, params).fetchall()
                    return [self._row_to_conclusion(row) for row in rows]
            except Exception as e:
                logger.warning(f"结论列表加载失败: {e}")
                return []

    @staticmethod
    def _row_to_conclusion(row: sqlite3.Row) -> Conclusion:
        """将数据库行转换为 Conclusion 实例。"""
        return Conclusion(
            conclusion_id=row[0],
            content=row[1],
            confidence=row[2],
            applicable_conditions=json.loads(row[3]),
            historical_cases=json.loads(row[4]),
            status=row[5],
            created_at=row[6],
            source=row[7],
        )

    def clear(self) -> int:
        """清空存储。

        Returns:
            删除的条目数。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute("DELETE FROM conclusions")
                    conn.commit()
                    return cursor.rowcount
            except Exception as e:
                logger.warning(f"结论清空失败: {e}")
                return 0

    def export_to_json(self, output_path: str) -> int:
        """导出所有结论到 JSON 文件。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM conclusions").fetchall()
                    data = [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"导出结论失败: {e}")
                return 0
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"ConclusionStore 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入结论。"""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    for item in data:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO conclusions
                            (conclusion_id, content, confidence, applicable_conditions,
                             historical_cases, status, created_at, source)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                item.get("conclusion_id", ""),
                                item.get("content", ""),
                                item.get("confidence", 0.0),
                                json.dumps(item.get("applicable_conditions", []), ensure_ascii=False),
                                json.dumps(item.get("historical_cases", []), ensure_ascii=False),
                                item.get("status", "active"),
                                item.get("created_at", 0.0),
                                item.get("source", ""),
                            ),
                        )
                        count += 1
                    conn.commit()
            except Exception as e:
                logger.warning(f"导入结论失败: {e}")
        logger.info(f"ConclusionStore 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count


class ConflictResolver:
    """冲突消解器。

    处理新旧结论冲突，遵循"永不覆盖旧结论"原则。
    新增：结论持久化支持。
    """

    def __init__(
        self,
        detector: ConflictDetector | None = None,
        store: ConclusionStore | None = None,
    ) -> None:
        """初始化消解器。

        Args:
            detector: 冲突检测器实例。
            store: 结论存储实例，为 None 时使用内存存储。
        """
        self.detector = detector or ConflictDetector()
        self.store = store or ConclusionStore()

    def resolve(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
    ) -> dict[str, Any]:
        """消解新旧结论冲突。

        策略：
        1. 直接冲突 → 旧结论标记 deprecated，新结论添加边界条件
        2. 范围冲突 → 合并适用范围，保留两者
        3. 时效冲突 → 标记时间维度，保留两者
        4. 无冲突 → 新结论直接生效

        Args:
            old_conclusion: 旧结论。
            new_conclusion: 新结论。

        Returns:
            消解结果，包含处理后的结论列表和决策说明。
        """
        detection = self.detector.detect(old_conclusion, new_conclusion)

        if not detection["is_conflict"]:
            logger.info("无冲突，新结论直接生效")
            new_conclusion.status = "active"
            return {
                "action": "accept",
                "conclusions": [old_conclusion, new_conclusion],
                "reason": "无冲突",
                "detection": detection,
            }

        conflict_type = detection["type"]
        logger.info(
            f"检测到冲突: type={conflict_type}, "
            f"severity={detection['severity']}"
        )

        if conflict_type == "direct":
            return self._resolve_direct(old_conclusion, new_conclusion, detection)
        elif conflict_type == "scope":
            return self._resolve_scope(old_conclusion, new_conclusion, detection)
        elif conflict_type == "temporal":
            return self._resolve_temporal(old_conclusion, new_conclusion, detection)
        else:
            return self._resolve_generic(old_conclusion, new_conclusion, detection)

    def _resolve_direct(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
        detection: dict[str, Any],
    ) -> dict[str, Any]:
        """消解直接冲突。

        旧结论标记 deprecated，新结论添加边界条件。
        """
        # 旧结论标记废弃，但保留
        old_conclusion.status = "deprecated"
        old_conclusion.content += (
            f"\n\n[DEPRECATED at {time.strftime('%Y-%m-%d')}] "
            f"被新结论替代。原因: {detection['reason']}"
        )

        # 新结论添加边界条件（排除旧结论的适用场景）
        new_conclusion.applicable_conditions.extend([
            f"非旧结论场景: {cond}"
            for cond in old_conclusion.applicable_conditions
        ])
        new_conclusion.status = "active"

        return {
            "action": "deprecate_old",
            "conclusions": [old_conclusion, new_conclusion],
            "reason": (
                f"直接冲突: {detection['reason']}。"
                f"旧结论标记 deprecated，新结论添加边界条件后生效。"
            ),
            "detection": detection,
        }

    def _resolve_scope(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
        detection: dict[str, Any],
    ) -> dict[str, Any]:
        """消解范围冲突。

        合并适用范围，两者都保留。
        """
        # 合并适用条件
        merged_conditions = list(set(
            old_conclusion.applicable_conditions +
            new_conclusion.applicable_conditions
        ))

        old_conclusion.applicable_conditions = merged_conditions
        new_conclusion.applicable_conditions = merged_conditions

        # 添加范围说明
        old_conclusion.content += (
            f"\n\n[SCOPE] 适用范围: {', '.join(merged_conditions)}"
        )
        new_conclusion.content += (
            f"\n\n[SCOPE] 适用范围: {', '.join(merged_conditions)}"
        )

        return {
            "action": "merge_scope",
            "conclusions": [old_conclusion, new_conclusion],
            "reason": (
                f"范围冲突: {detection['reason']}。"
                f"合并适用范围，两者均保留。"
            ),
            "detection": detection,
        }

    def _resolve_temporal(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
        detection: dict[str, Any],
    ) -> dict[str, Any]:
        """消解时效冲突。

        标记时间维度，两者都保留。
        """
        # 添加时间维度标注
        old_conclusion.content += (
            f"\n\n[TEMPORAL] 时效标注: 该结论基于特定时间窗口，"
            f"可能随时间变化。"
        )
        new_conclusion.content += (
            f"\n\n[TEMPORAL] 时效标注: 该结论基于特定时间窗口，"
            f"可能随时间变化。"
        )

        return {
            "action": "temporal_mark",
            "conclusions": [old_conclusion, new_conclusion],
            "reason": (
                f"时效冲突: {detection['reason']}。"
                f"标记时间维度，两者均保留。"
            ),
            "detection": detection,
        }

    def _resolve_generic(
        self,
        old_conclusion: Conclusion,
        new_conclusion: Conclusion,
        detection: dict[str, Any],
    ) -> dict[str, Any]:
        """通用冲突消解。

        保守策略：保留两者，添加冲突标记。
        """
        old_conclusion.content += (
            f"\n\n[CONFLICT] 与新结论存在冲突: {detection['reason']}"
        )
        new_conclusion.content += (
            f"\n\n[CONFLICT] 与旧结论存在冲突: {detection['reason']}"
        )

        return {
            "action": "preserve_both",
            "conclusions": [old_conclusion, new_conclusion],
            "reason": (
                f"未分类冲突: {detection['reason']}。"
                f"保守策略：保留两者并添加冲突标记。"
            ),
            "detection": detection,
        }

    def batch_resolve(
        self,
        conclusions: list[Conclusion],
        new_conclusion: Conclusion,
    ) -> dict[str, Any]:
        """批量消解：将新结论与历史结论列表逐一检测冲突。

        Args:
            conclusions: 历史结论列表。
            new_conclusion: 新结论。

        Returns:
            批量消解结果。
        """
        results = []
        # 使用 dict 按 conclusion_id 去重，确保所有修改过的历史结论都被保留
        all_conclusions: dict[str, Conclusion] = {new_conclusion.conclusion_id: new_conclusion}

        for old in conclusions:
            result = self.resolve(old, new_conclusion)
            results.append({
                "old_conclusion_id": old.conclusion_id,
                "detection": result["detection"],
                "action": result["action"],
            })
            # 收集本轮 resolve 返回的所有结论（去重）
            for c in result["conclusions"]:
                all_conclusions[c.conclusion_id] = c

        final_conclusions = list(all_conclusions.values())

        # 持久化所有结论
        for c in final_conclusions:
            self.store.save(c)

        return {
            "new_conclusion": new_conclusion,
            "conflict_results": results,
            "final_conclusions": final_conclusions,
        }

    def save_conclusion(self, conclusion: Conclusion) -> None:
        """保存结论到存储。

        Args:
            conclusion: 结论实例。
        """
        self.store.save(conclusion)

    def load_history(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[Conclusion]:
        """加载历史结论。

        Args:
            status: 按状态过滤。
            limit: 最大数量。

        Returns:
            结论列表。
        """
        return self.store.load_all(status=status, limit=limit)
