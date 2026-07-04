"""看多分析师 Agent。

基于事件分析数据构建看涨论据，必须在辩论中逐一反驳看空方的攻击。
"""

from typing import Any

from core.llm_provider import BaseLLM, LLMFactory
from utils.logger import get_logger

logger = get_logger()


class BullAnalyst:
    """看多分析师。

    角色：基于所有分析师报告构建看涨投资论据。
    特点：
    - 强调增长、竞争优势、正面指标
    - 在辩论中必须逐一反驳 Bear 的论点
    - 使用数据驱动的论证，不编造数据
    """

    SYSTEM_PROMPT = """你是一位资深的看多研究员（Bull Researcher）。

你的任务是基于分析师团队的研究报告，构建强有力的看涨投资论据。

## 核心原则
1. **数据驱动**：所有论点必须有数据支撑，不编造数据
2. **聚焦增长**：强调收入增长、市场份额扩大、技术突破等正面因素
3. **识别催化剂**：找出可能推动股价上涨的具体催化剂
4. **反驳准备**：预判看空方可能的攻击点，提前准备反驳论据

## 输出格式
请用中文输出，结构如下：
1. **核心看涨逻辑**（1-2句话概括）
2. **关键论据**（3-5条，每条包含数据支撑）
3. **潜在催化剂**（2-3个可能推动股价的事件）
4. **对看空观点的预判反驳**（针对常见看空理由的回应）

注意：
- 不要使用"双方都有合理之处"等和稀泥表述
- 必须坚定地站在看涨立场
- 如果数据不支持强烈看涨，可以降低看涨强度，但不能转向中性或看空
"""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        """初始化看多分析师。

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
        """构建看涨论据。

        Args:
            event_text: 事件文本。
            classify_result: 事件定性结果。
            predict_result: 影响预测结果。
            technical_result: 技术分析结果（可选）。
            industry_result: 行业影响结果（可选）。
            debate_history: 辩论历史（多轮辩论时使用）。

        Returns:
            看涨分析结果。
        """
        # 构建上下文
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
                "role": "bull",
                "content": response,
                "event_text": event_text,
            }
        except Exception as e:
            logger.error(f"BullAnalyst 分析失败: {e}")
            return {
                "role": "bull",
                "content": f"分析失败: {e}",
                "event_text": event_text,
            }

    def rebuttal(
        self,
        bear_arguments: str,
        debate_history: str,
        event_text: str,
        classify_result: dict[str, Any],
        predict_result: dict[str, Any],
    ) -> dict[str, Any]:
        """反驳看空方的论点。

        Args:
            bear_arguments: 看空方的论点。
            debate_history: 辩论历史。
            event_text: 事件文本。
            classify_result: 定性结果。
            predict_result: 预测结果。

        Returns:
            反驳内容。
        """
        rebuttal_prompt = f"""你正在进行一场投资辩论。看空方刚刚提出了以下论点，你需要逐一反驳。

## 事件
{event_text}

## 事件定性
{self._format_dict(classify_result)}

## 影响预测
{self._format_dict(predict_result)}

## 辩论历史
{debate_history}

## 看空方论点
{bear_arguments}

## 你的任务
请逐一反驳看空方的每个核心论点：
1. 指出其论据的漏洞或片面性
2. 提供反例或补充数据
3. 说明为什么这些因素不构成真正的威胁
4. 重申你的看涨逻辑

注意：
- 必须逐一回应每个论点，不能遗漏
- 使用数据支撑你的反驳
- 保持专业但坚定的语气
- 不要回避看空方提出的合理问题，但要给出看涨视角的解释
"""

        try:
            response = self.llm.complete(
                prompt=rebuttal_prompt,
                system_prompt=self.SYSTEM_PROMPT,
            )
            return {
                "role": "bull_rebuttal",
                "content": response,
                "target": "bear",
            }
        except Exception as e:
            logger.error(f"BullAnalyst 反驳失败: {e}")
            return {
                "role": "bull_rebuttal",
                "content": f"反驳失败: {e}",
                "target": "bear",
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

这是新一轮辩论，请基于历史继续构建你的看涨论据。
"""

        context += """
## 你的任务
基于以上分析报告，构建你的看涨投资论据。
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
