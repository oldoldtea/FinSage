"""冲突检测与消解模块。

检测新旧结论之间的冲突，永不覆盖旧结论，标记 Deprecated，
保留历史案例，引入边界条件。
"""

import json
import time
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


class ConflictResolver:
    """冲突消解器。

    处理新旧结论冲突，遵循"永不覆盖旧结论"原则。
    """

    def __init__(self, detector: ConflictDetector | None = None) -> None:
        """初始化消解器。

        Args:
            detector: 冲突检测器实例。
        """
        self.detector = detector or ConflictDetector()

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
        final_conclusions = [new_conclusion]

        for old in conclusions:
            result = self.resolve(old, new_conclusion)
            results.append({
                "old_conclusion_id": old.conclusion_id,
                "detection": result["detection"],
                "action": result["action"],
            })
            final_conclusions = result["conclusions"]

        return {
            "new_conclusion": new_conclusion,
            "conflict_results": results,
            "final_conclusions": final_conclusions,
        }
