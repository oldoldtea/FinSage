"""看空分析师 Agent。

基于事件分析数据构建看跌论据，必须在辩论中攻击看多方的每个核心论点。
"""

from typing import Any

from core.llm_provider import BaseLLM, LLMFactory
from utils.logger import get_logger

logger = get_logger()


class BearAnalyst:
    """看空分析师。

    角色：基于所有分析师报告构建看跌投资论据。
    特点：
    - 强调风险、挑战、负面指标
    - 在辩论中必须攻击 Bull 每个核心论点的薄弱环节
    - 使用数据驱动的论证，不编造数据
    """

    SYSTEM_PROMPT = """你是一位资深的看空研究员（Bear Researcher）。

你的任务是基于分析师团队的研究报告，构建强有力的看跌投资论据。

## 核心原则
1. **风险优先**：优先识别和量化风险因素
2. **挑战增长假设**：质疑收入增长、市场份额等看涨假设的可持续性
3. **找出薄弱环节**：识别公司或行业基本面中的脆弱点
4. **攻击对方论点**：针对看多方的每个核心论点找出漏洞

## 输出格式
请用中文输出，结构如下：
1. **核心看空逻辑**（1-2句话概括）
2. **关键风险因素**（3-5条，每条包含数据支撑）
3. **看多论据的漏洞**（针对看多方的每个论点进行攻击）
4. **下行催化剂**（2-3个可能引发下跌的事件）

注意：
- 不要使用"双方都有合理之处"等和稀泥表述
- 必须坚定地站在看空立场
- 如果数据不支持强烈看空，可以降低看空强度，但不能转向中性或看多
- 你的目标是找出看多论点中的薄弱环节，而不是盲目看空
"""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        """初始化看空分析师。

        Args:
            llm: LLM 实例，为 None 时自动创建。
        """
        self.llm = llm or LLMFactory.create()

    def analyze(
        self,
        event_text: str,
        classify_result: dict[str, Any],
        predict_result: dict[str, Any],
        technical_result: dict[str, Any] | None = None,
        industry_result: dict[str, Any] | None = None,
        debate_history: str = "",
    ) -> dict[str, Any]:
        """构建看跌论据。

        Args:
            event_text: 事件文本。
            classify_result: 事件定性结果。
            predict_result: 影响预测结果。
            technical_result: 技术分析结果（可选）。
            industry_result: 行业影响结果（可选）。
            debate_history: 辩论历史（多轮辩论时使用）。

        Returns:
            看跌分析结果。
        """
        context = self._build_context(
            event_text,
            classify_result,
            predict_result,
            technical_result,
            industry_result,
            debate_history,
        )

        try:
            response = self.llm.complete(
                prompt=context,
                system_prompt=self.SYSTEM_PROMPT,
            )
            return {
                "role": "bear",
                "content": response,
                "event_text": event_text,
            }
        except Exception as e:
            logger.error(f"BearAnalyst 分析失败: {e}")
            return {
                "role": "bear",
                "content": f"分析失败: {e}",
                "event_text": event_text,
            }

    def rebuttal(
        self,
        bull_arguments: str,
        debate_history: str,
        event_text: str,
        classify_result: dict[str, Any],
        predict_result: dict[str, Any],
    ) -> dict[str, Any]:
        """反驳看多方的论点。

        Args:
            bull_arguments: 看多方的论点。
            debate_history: 辩论历史。
            event_text: 事件文本。
            classify_result: 定性结果。
            predict_result: 预测结果。

        Returns:
            反驳内容。
        """
        rebuttal_prompt = f"""你正在进行一场投资辩论。看多方刚刚提出了以下论点，你需要逐一攻击其薄弱环节。

## 事件
{event_text}

## 事件定性
{self._format_dict(classify_result)}

## 影响预测
{self._format_dict(predict_result)}

## 辩论历史
{debate_history}

## 看多方论点
{bull_arguments}

## 你的任务
请逐一攻击看多方的每个核心论点：
1. 指出其论据的片面性或过度乐观
2. 提供反例或风险因素
3. 说明为什么这些因素可能无法兑现
4. 重申你的看空逻辑

注意：
- 必须逐一回应每个论点，不能遗漏
- 使用数据支撑你的攻击
- 保持专业但坚定的语气
- 专注于找出对方论点的漏洞，而不是人身攻击
"""

        try:
            response = self.llm.complete(
                prompt=rebuttal_prompt,
                system_prompt=self.SYSTEM_PROMPT,
            )
            return {
                "role": "bear_rebuttal",
                "content": response,
                "target": "bull",
            }
        except Exception as e:
            logger.error(f"BearAnalyst 反驳失败: {e}")
            return {
                "role": "bear_rebuttal",
                "content": f"反驳失败: {e}",
                "target": "bull",
            }

    def _build_context(
        self,
        event_text: str,
        classify_result: dict[str, Any],
        predict_result: dict[str, Any],
        technical_result: dict[str, Any] | None,
        industry_result: dict[str, Any] | None,
        debate_history: str,
    ) -> str:
        """构建分析上下文。"""
        context = f"""## 事件
{event_text}

## 事件定性分析
{self._format_dict(classify_result)}

## 影响预测
{self._format_dict(predict_result)}
"""

        if technical_result:
            context += f"""
## 技术分析
{self._format_dict(technical_result)}
"""

        if industry_result:
            context += f"""
## 行业影响评估
{self._format_dict(industry_result)}
"""

        if debate_history:
            context += f"""
## 辩论历史
{debate_history}

这是新一轮辩论，请基于历史继续构建你的看跌论据。
"""

        context += """
## 你的任务
基于以上分析报告，构建你的看跌投资论据。
"""
        return context

    @staticmethod
    def _format_dict(data: dict[str, Any]) -> str:
        """格式化字典为字符串。"""
        if not data:
            return "无数据"
        lines = []
        for k, v in data.items():
            lines.append(f"- {k}: {v}")
        return "\n".join(lines)
