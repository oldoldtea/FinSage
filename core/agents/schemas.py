"""信号标准化模块。

全系统统一的信号输出格式，便于聚合、比较和可视化。
"""

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class SignalLevel(str, Enum):
    """信号等级。"""

    STRONG_BULLISH = "strong_bullish"  # 强烈买入
    BULLISH = "bullish"  # 买入
    NEUTRAL = "neutral"  # 持有/观望
    BEARISH = "bearish"  # 卖出
    STRONG_BEARISH = "strong_bearish"  # 强烈卖出


class TimeHorizon(str, Enum):
    """时间周期。"""

    SHORT = "short"  # 短期（1-5天）
    MEDIUM = "medium"  # 中期（1-3月）
    LONG = "long"  # 长期（6月以上）


class SignalOutput(BaseModel):
    """标准化信号输出。

    所有分析模块（定性、影响预测、技术分析、行业影响、投资人角色等）
    必须输出此格式，便于上层聚合和比较。
    """

    signal: SignalLevel = Field(
        ..., description="信号等级：强烈买入/买入/中性/卖出/强烈卖出"
    )
    confidence: int = Field(
        ..., ge=0, le=100, description="置信度 0-100"
    )
    reasoning: str = Field(
        ..., max_length=500, description="推理说明，不超过500字"
    )
    target_price: Optional[float] = Field(
        None, description="目标价（如有）"
    )
    stop_loss: Optional[float] = Field(
        None, description="止损价（如有）"
    )
    time_horizon: TimeHorizon = Field(
        TimeHorizon.SHORT, description="时间周期"
    )
    source: str = Field(
        "", description="来源模块名，如 'classify', 'technical', 'buffett'"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="额外元数据"
    )

    @field_validator("reasoning")
    @classmethod
    def truncate_reasoning(cls, v: str) -> str:
        """截断过长的推理说明。"""
        if len(v) > 500:
            return v[:497] + "..."
        return v

    def to_dict(self) -> dict[str, Any]:
        """转换为字典。"""
        return {
            "signal": self.signal.value,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "target_price": self.target_price,
            "stop_loss": self.stop_loss,
            "time_horizon": self.time_horizon.value,
            "source": self.source,
            "metadata": self.metadata,
        }

    @classmethod
    def from_raw(
        cls,
        signal_str: str,
        confidence: float,
        reasoning: str,
        **kwargs: Any,
    ) -> "SignalOutput":
        """从原始字符串创建 SignalOutput。

        Args:
            signal_str: 信号字符串，支持中文和英文。
            confidence: 置信度 0-1 或 0-100。
            reasoning: 推理说明。
            **kwargs: 其他字段。

        Returns:
            SignalOutput 实例。
        """
        # 信号映射
        signal_map = {
            "强烈买入": SignalLevel.STRONG_BULLISH,
            "买入": SignalLevel.BULLISH,
            "看涨": SignalLevel.BULLISH,
            "利好": SignalLevel.BULLISH,
            "中性": SignalLevel.NEUTRAL,
            "观望": SignalLevel.NEUTRAL,
            "持有": SignalLevel.NEUTRAL,
            "卖出": SignalLevel.BEARISH,
            "看跌": SignalLevel.BEARISH,
            "利空": SignalLevel.BEARISH,
            "强烈卖出": SignalLevel.STRONG_BEARISH,
            "strong_bullish": SignalLevel.STRONG_BULLISH,
            "bullish": SignalLevel.BULLISH,
            "neutral": SignalLevel.NEUTRAL,
            "bearish": SignalLevel.BEARISH,
            "strong_bearish": SignalLevel.STRONG_BEARISH,
        }

        signal = signal_map.get(signal_str.strip().lower(), SignalLevel.NEUTRAL)

        # 置信度归一化到 0-100
        if confidence <= 1.0:
            confidence = int(confidence * 100)
        else:
            confidence = int(min(confidence, 100))

        return cls(
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
            **kwargs,
        )

    @property
    def score(self) -> float:
        """计算信号得分（-100 到 +100）。

        Returns:
            得分值，正值看多，负值看空。
        """
        score_map = {
            SignalLevel.STRONG_BULLISH: 100,
            SignalLevel.BULLISH: 50,
            SignalLevel.NEUTRAL: 0,
            SignalLevel.BEARISH: -50,
            SignalLevel.STRONG_BEARISH: -100,
        }
        base = score_map.get(self.signal, 0)
        # 置信度加权
        return base * (self.confidence / 100)

    @property
    def is_bullish(self) -> bool:
        """是否看涨。"""
        return self.signal in (
            SignalLevel.STRONG_BULLISH,
            SignalLevel.BULLISH,
        )

    @property
    def is_bearish(self) -> bool:
        """是否看跌。"""
        return self.signal in (
            SignalLevel.STRONG_BEARISH,
            SignalLevel.BEARISH,
        )


def aggregate_signals(
    signals: list[SignalOutput],
    weights: list[float] | None = None,
) -> SignalOutput:
    """聚合多个信号。

    使用加权平均计算综合信号。

    Args:
        signals: 信号列表。
        weights: 权重列表，为 None 时等权重。

    Returns:
        综合信号。
    """
    if not signals:
        return SignalOutput(
            signal=SignalLevel.NEUTRAL,
            confidence=0,
            reasoning="无信号可聚合",
            source="aggregator",
        )

    if weights is None:
        weights = [1.0] * len(signals)

    if len(weights) != len(signals):
        weights = [1.0] * len(signals)

    # 加权平均得分
    total_weight = sum(weights)
    if total_weight == 0:
        total_weight = 1.0

    weighted_score = sum(
        s.score * w for s, w in zip(signals, weights)
    ) / total_weight

    # 加权平均置信度
    weighted_confidence = sum(
        s.confidence * w for s, w in zip(signals, weights)
    ) / total_weight

    # 得分映射回信号等级
    if weighted_score >= 75:
        signal = SignalLevel.STRONG_BULLISH
    elif weighted_score >= 25:
        signal = SignalLevel.BULLISH
    elif weighted_score <= -75:
        signal = SignalLevel.STRONG_BEARISH
    elif weighted_score <= -25:
        signal = SignalLevel.BEARISH
    else:
        signal = SignalLevel.NEUTRAL

    # 收集推理
    reasoning_parts = []
    for s in signals:
        reasoning_parts.append(f"[{s.source}] {s.signal.value}(置信度{s.confidence}): {s.reasoning[:80]}...")

    return SignalOutput(
        signal=signal,
        confidence=int(weighted_confidence),
        reasoning="\n".join(reasoning_parts[:5]),  # 最多5条
        source="aggregator",
    )
