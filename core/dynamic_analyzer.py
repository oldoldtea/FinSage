"""动态分析执行策略模块。

根据分析周期动态调整宏观/技术/另类数据的权重，
生成差异化的分析 Prompt。
"""

from enum import Enum
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class AnalysisHorizon(Enum):
    """分析时间周期。"""

    SHORT_TERM = "short"      # < 5 天
    MEDIUM_TERM = "medium"    # 1-3 月
    LONG_TERM = "long"        # > 6 月
    UNKNOWN = "unknown"


class AnalysisStrategy:
    """分析策略。

    定义特定时间周期下的分析权重和策略说明。
    """

    def __init__(
        self,
        horizon: AnalysisHorizon,
        macro_weight: float,
        technical_weight: float,
        alternative_weight: float,
        description: str,
    ) -> None:
        """初始化策略。

        Args:
            horizon: 时间周期。
            macro_weight: 宏观权重 (0-1)。
            technical_weight: 技术权重 (0-1)。
            alternative_weight: 另类数据权重 (0-1)。
            description: 策略描述。
        """
        self.horizon = horizon
        self.macro_weight = macro_weight
        self.technical_weight = technical_weight
        self.alternative_weight = alternative_weight
        self.description = description

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "horizon": self.horizon.value,
            "macro_weight": self.macro_weight,
            "technical_weight": self.technical_weight,
            "alternative_weight": self.alternative_weight,
            "description": self.description,
        }


class DynamicAnalyzer:
    """动态分析器。

    根据分析周期自动选择策略，生成差异化分析 Prompt。
    """

    # 预定义策略
    STRATEGIES = {
        AnalysisHorizon.SHORT_TERM: AnalysisStrategy(
            horizon=AnalysisHorizon.SHORT_TERM,
            macro_weight=0.3,
            technical_weight=0.7,
            alternative_weight=0.0,
            description="短期分析（<5天）：技术主导，宏观辅助",
        ),
        AnalysisHorizon.MEDIUM_TERM: AnalysisStrategy(
            horizon=AnalysisHorizon.MEDIUM_TERM,
            macro_weight=0.5,
            technical_weight=0.5,
            alternative_weight=0.0,
            description="中期分析（1-3月）：宏观技术均衡",
        ),
        AnalysisHorizon.LONG_TERM: AnalysisStrategy(
            horizon=AnalysisHorizon.LONG_TERM,
            macro_weight=0.8,
            technical_weight=0.2,
            alternative_weight=0.0,
            description="长期分析（>6月）：宏观主导，技术辅助",
        ),
        AnalysisHorizon.UNKNOWN: AnalysisStrategy(
            horizon=AnalysisHorizon.UNKNOWN,
            macro_weight=0.4,
            technical_weight=0.4,
            alternative_weight=0.2,
            description="未指定周期：均衡策略，引入另类数据",
        ),
    }

    @classmethod
    def detect_horizon(cls, query: str) -> AnalysisHorizon:
        """从查询中检测时间周期。

        Args:
            query: 用户查询文本。

        Returns:
            检测到的分析周期。
        """
        query_lower = query.lower()

        short_keywords = [
            "短期", "短线", "日内", "今天", "明天", "本周", "下周",
            "几天", "超短", "t+0", "t+1", "短线交易", "日内交易",
            "short term", "day trade", "swing", "1天", "3天", "5天",
        ]
        medium_keywords = [
            "中期", "中线", "波段", "1个月", "3个月", "一季度",
            "季度", "半年", "medium term", "1月后", "2月后", "3月后",
        ]
        long_keywords = [
            "长期", "长线", "价值投资", "1年", "3年", "5年", "十年",
            "long term", "value investing", "buy and hold", "1年以上",
        ]

        for kw in short_keywords:
            if kw in query_lower:
                return AnalysisHorizon.SHORT_TERM
        for kw in medium_keywords:
            if kw in query_lower:
                return AnalysisHorizon.MEDIUM_TERM
        for kw in long_keywords:
            if kw in query_lower:
                return AnalysisHorizon.LONG_TERM

        return AnalysisHorizon.UNKNOWN

    @classmethod
    def get_strategy(cls, horizon: AnalysisHorizon) -> AnalysisStrategy:
        """获取指定周期的策略。

        优先从策略进化存储加载优化后的策略。

        Args:
            horizon: 时间周期。

        Returns:
            对应的分析策略。
        """
        # 尝试加载优化后的策略
        try:
            from core.cognitive_iterator import StrategyEvolutionStore

            store = StrategyEvolutionStore()
            optimized = store.get_latest(horizon.value)
            if optimized:
                logger.info(
                    f"使用优化策略: {horizon.value} "
                    f"macro={optimized['macro_weight']:.2f} "
                    f"technical={optimized['technical_weight']:.2f}"
                )
                return AnalysisStrategy(
                    horizon=horizon,
                    macro_weight=optimized["macro_weight"],
                    technical_weight=optimized["technical_weight"],
                    alternative_weight=optimized["alternative_weight"],
                    description=f"优化策略({horizon.value}): 基于验证数据动态调整",
                )
        except Exception as e:
            logger.debug(f"加载优化策略失败: {e}")

        return cls.STRATEGIES.get(horizon, cls.STRATEGIES[AnalysisHorizon.UNKNOWN])

    @classmethod
    def get_strategy_by_horizon_str(cls, horizon_str: str) -> AnalysisStrategy | None:
        """通过字符串获取策略。

        Args:
            horizon_str: 时间周期字符串（short/medium/long/unknown）。

        Returns:
            分析策略，未找到返回 None。
        """
        mapping = {
            "short": AnalysisHorizon.SHORT_TERM,
            "medium": AnalysisHorizon.MEDIUM_TERM,
            "long": AnalysisHorizon.LONG_TERM,
            "unknown": AnalysisHorizon.UNKNOWN,
        }
        horizon = mapping.get(horizon_str)
        if horizon is None:
            return None
        return cls.STRATEGIES.get(horizon)

    @classmethod
    def build_prompt(
        cls,
        query: str,
        horizon: AnalysisHorizon | None = None,
    ) -> dict[str, Any]:
        """构建差异化分析 Prompt。

        Args:
            query: 用户查询。
            horizon: 时间周期，为 None 时自动检测。

        Returns:
            包含 system_prompt、user_prompt、strategy 的字典。
        """
        if horizon is None:
            horizon = cls.detect_horizon(query)

        strategy = cls.get_strategy(horizon)

        system_prompt = cls._build_system_prompt(strategy)
        user_prompt = f"请分析以下事件/市场情况：\n\n{query}"

        logger.info(
            f"动态分析策略: horizon={horizon.value}, "
            f"macro={strategy.macro_weight}, "
            f"technical={strategy.technical_weight}"
        )

        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "strategy": strategy.to_dict(),
            "horizon": horizon.value,
        }

    @classmethod
    def _build_system_prompt(cls, strategy: AnalysisStrategy) -> str:
        """根据策略构建系统 Prompt。

        Args:
            strategy: 分析策略。

        Returns:
            系统 Prompt。
        """
        base_prompt = """你是一位专业的 A 股事件分析专家。请根据以下权重策略进行分析：

"""

        # 权重说明
        weight_section = f"""【分析权重】
- 宏观逻辑权重: {strategy.macro_weight * 100:.0f}%
- 技术分析权重: {strategy.technical_weight * 100:.0f}%
- 另类数据权重: {strategy.alternative_weight * 100:.0f}%

"""

        # 差异化分析要求
        if strategy.horizon == AnalysisHorizon.SHORT_TERM:
            focus_section = """【短期分析要求】
1. 重点关注技术面：K线形态、量价关系、支撑阻力位、资金流向
2. 宏观因素仅作辅助：关注日内/短期政策公告、突发消息
3. 不关注长期基本面变化
4. 给出明确的短期操作建议（1-5天）
5. 设置严格的止损位

"""
        elif strategy.horizon == AnalysisHorizon.MEDIUM_TERM:
            focus_section = """【中期分析要求】
1. 宏观与技术并重：政策周期与趋势分析结合
2. 关注行业轮动和板块效应
3. 分析资金面的中期变化（北向资金、融资余额等）
4. 给出波段操作建议（1-3个月）
5. 关注关键时间节点的政策窗口

"""
        elif strategy.horizon == AnalysisHorizon.LONG_TERM:
            focus_section = """【长期分析要求】
1. 宏观逻辑主导：经济周期、政策导向、产业趋势
2. 技术分析仅作入场时机参考
3. 深度分析行业竞争格局和公司护城河
4. 关注估值水平和盈利能力的长期趋势
5. 给出长期配置建议（6个月以上）
6. 评估结构性风险和系统性风险

"""
        else:
            focus_section = """【综合分析要求】
1. 均衡考虑宏观、技术和另类数据
2. 明确分析的时间维度
3. 给出分周期（短/中/长）的差异化观点
4. 标注各维度信息的置信度

"""

        output_section = """【输出要求】
请输出 JSON 格式：
{
  "event_type": "事件类型",
  "classification": "macro|technical|alternative|mixed",
  "horizon": "short|medium|long",
  "analysis": {
    "macro": "宏观分析",
    "technical": "技术分析",
    "alternative": "另类数据分析（如有）"
  },
  "conclusion": "综合结论",
  "confidence": 0.85,
  "action": "建议操作",
  "risk_factors": ["风险因素1", "风险因素2"],
  "applicable_conditions": ["适用条件1"]
}"""

        return base_prompt + weight_section + focus_section + output_section

    @classmethod
    def adjust_weights(
        cls,
        horizon: AnalysisHorizon,
        macro_override: float | None = None,
        technical_override: float | None = None,
        alternative_override: float | None = None,
    ) -> AnalysisStrategy:
        """手动调整权重。

        Args:
            horizon: 时间周期。
            macro_override: 宏观权重覆盖值。
            technical_override: 技术权重覆盖值。
            alternative_override: 另类数据权重覆盖值。

        Returns:
            调整后的策略。
        """
        base = cls.get_strategy(horizon)

        new_strategy = AnalysisStrategy(
            horizon=horizon,
            macro_weight=macro_override if macro_override is not None else base.macro_weight,
            technical_weight=technical_override if technical_override is not None else base.technical_weight,
            alternative_weight=alternative_override if alternative_override is not None else base.alternative_weight,
            description=f"{base.description} (手动调整)",
        )

        logger.info(
            f"手动调整权重: macro={new_strategy.macro_weight}, "
            f"technical={new_strategy.technical_weight}, "
            f"alternative={new_strategy.alternative_weight}"
        )

        return new_strategy
