"""辩论管理器。

管理多空辩论流程，包括状态追踪、多轮辩论、结果综合。
"""

import time
from dataclasses import dataclass, field
from typing import Any

from core.agents.bear_analyst import BearAnalyst
from core.agents.bull_analyst import BullAnalyst
from core.llm_provider import BaseLLM, LLMFactory
from utils.logger import get_logger

logger = get_logger()


@dataclass
class DebateRound:
    """辩论轮次记录。"""

    round_num: int
    bull_content: str = ""
    bear_content: str = ""
    bull_rebuttal: str = ""
    bear_rebuttal: str = ""


@dataclass
class DebateResult:
    """辩论结果。"""

    bull_case: str = ""  # 看多论据
    bear_case: str = ""  # 看空论据
    rounds: list[DebateRound] = field(default_factory=list)
    final_judgment: str = ""  # 综合研判
    confidence: int = 0  # 综合置信度
    recommendation: str = ""  # 最终建议
    debate_time: float = 0.0  # 辩论耗时

    def to_dict(self) -> dict[str, Any]:
        """转换为字典。"""
        return {
            "bull_case": self.bull_case,
            "bear_case": self.bear_case,
            "rounds": [
                {
                    "round_num": r.round_num,
                    "bull": r.bull_content[:200] + "..." if len(r.bull_content) > 200 else r.bull_content,
                    "bear": r.bear_content[:200] + "..." if len(r.bear_content) > 200 else r.bear_content,
                }
                for r in self.rounds
            ],
            "final_judgment": self.final_judgment,
            "confidence": self.confidence,
            "recommendation": self.recommendation,
            "debate_time": round(self.debate_time, 2),
        }


class DebateManager:
    """辩论管理器。

    管理多空辩论的完整流程：
    1. Bull 先发言（构建看涨论据）
    2. Bear 回应（构建看跌论据 + 攻击 Bull）
    3. Bull 反驳（逐一回应 Bear 的攻击）
    4. Bear 再反驳（逐一回应 Bull 的反驳）
    5. ...（可配置轮数）
    6. Research Manager 综合研判

    参考 TradingAgents 的 InvestDebateState 设计。
    """

    def __init__(
        self,
        max_rounds: int = 1,
        bull_analyst: BullAnalyst | None = None,
        bear_analyst: BearAnalyst | None = None,
        llm: BaseLLM | None = None,
    ) -> None:
        """初始化辩论管理器。

        Args:
            max_rounds: 最大辩论轮数（每轮 = Bull发言 + Bear回应）。
            bull_analyst: 看多分析师，为 None 时自动创建。
            bear_analyst: 看空分析师，为 None 时自动创建。
            llm: 综合研判用的 LLM，为 None 时自动创建。
        """
        self.max_rounds = max_rounds
        self.bull = bull_analyst or BullAnalyst()
        self.bear = bear_analyst or BearAnalyst()
        self.llm = llm or LLMFactory.create()

    def debate(
        self,
        event_text: str,
        classify_result: dict[str, Any],
        predict_result: dict[str, Any],
        technical_result: dict[str, Any] | None = None,
        industry_result: dict[str, Any] | None = None,
    ) -> DebateResult:
        """执行多空辩论。

        Args:
            event_text: 事件文本。
            classify_result: 定性结果。
            predict_result: 预测结果。
            technical_result: 技术分析结果。
            industry_result: 行业影响结果。

        Returns:
            辩论结果。
        """
        start_time = time.time()
        result = DebateResult()

        # 记录初始论据
        logger.info("=== 开始多空辩论 ===")

        # 第0轮：初始发言
        logger.info("[辩论] Bull 构建看涨论据...")
        bull_initial = self.bull.analyze(
            event_text=event_text,
            classify_result=classify_result,
            predict_result=predict_result,
            technical_result=technical_result,
            industry_result=industry_result,
        )
        result.bull_case = bull_initial["content"]

        logger.info("[辩论] Bear 构建看跌论据...")
        bear_initial = self.bear.analyze(
            event_text=event_text,
            classify_result=classify_result,
            predict_result=predict_result,
            technical_result=technical_result,
            industry_result=industry_result,
        )
        result.bear_case = bear_initial["content"]

        # 多轮辩论
        debate_history = f"""
=== 初始论据 ===

【看多方】
{result.bull_case}

【看空方】
{result.bear_case}
"""

        for round_num in range(1, self.max_rounds + 1):
            logger.info(f"[辩论] 第 {round_num} 轮...")

            round_record = DebateRound(round_num=round_num)

            # Bull 反驳 Bear 的初始论点
            logger.info(f"[辩论] 第 {round_num} 轮 - Bull 反驳...")
            bull_rebuttal = self.bull.rebuttal(
                bear_arguments=result.bear_case,
                debate_history=debate_history,
                event_text=event_text,
                classify_result=classify_result,
                predict_result=predict_result,
            )
            round_record.bull_rebuttal = bull_rebuttal["content"]

            # Bear 反驳 Bull 的初始论点
            logger.info(f"[辩论] 第 {round_num} 轮 - Bear 反驳...")
            bear_rebuttal = self.bear.rebuttal(
                bull_arguments=result.bull_case,
                debate_history=debate_history,
                event_text=event_text,
                classify_result=classify_result,
                predict_result=predict_result,
            )
            round_record.bear_rebuttal = bear_rebuttal["content"]

            result.rounds.append(round_record)

            # 更新辩论历史
            debate_history += f"""
=== 第 {round_num} 轮 ===

【看多方反驳】
{round_record.bull_rebuttal}

【看空方反驳】
{round_record.bear_rebuttal}
"""

        # 综合研判
        logger.info("[辩论] 综合研判...")
        judgment = self._synthesize_judgment(
            event_text=event_text,
            bull_case=result.bull_case,
            bear_case=result.bear_case,
            debate_history=debate_history,
            classify_result=classify_result,
        )

        result.final_judgment = judgment["judgment"]
        result.confidence = judgment["confidence"]
        result.recommendation = judgment["recommendation"]
        result.debate_time = time.time() - start_time

        logger.info(
            f"=== 辩论结束 === 建议: {result.recommendation} "
            f"(置信度: {result.confidence}%, 耗时: {result.debate_time:.1f}s)"
        )

        return result

    def _synthesize_judgment(
        self,
        event_text: str,
        bull_case: str,
        bear_case: str,
        debate_history: str,
        classify_result: dict[str, Any],
    ) -> dict[str, Any]:
        """综合研判。

        基于多空辩论的全部内容，给出最终投资建议。

        Args:
            event_text: 事件文本。
            bull_case: 看多论据。
            bear_case: 看空论据。
            debate_history: 完整辩论历史。
            classify_result: 定性结果。

        Returns:
            研判结果。
        """
        system_prompt = """你是一位资深的研究总监（Research Manager）。

你的任务是基于多空双方的辩论内容，做出最终的投资研判。

## 评判标准
1. **论据质量**：哪方的论据更有数据支撑？
2. **逻辑严密性**：哪方的推理更严密？
3. **风险收益比**：看多/看空的潜在收益 vs 风险
4. **催化剂确定性**：关键催化剂发生的概率

## 输出格式
请用中文输出 JSON 格式：
{
  "judgment": "综合研判结论（200字以内）",
  "confidence": 75,
  "recommendation": "强烈买入/买入/持有/卖出/强烈卖出",
  "key_factors": ["影响决策的最关键因素1", "关键因素2"],
  "risk_reminder": "主要风险提示"
}

注意：
- confidence 必须是 0-100 的整数
- recommendation 必须是五个选项之一
- 必须给出明确的方向，不能模棱两可
"""

        prompt = f"""## 事件
{event_text}

## 事件定性
{classify_result}

## 看多论据
{bull_case[:1500]}

## 看空论据
{bear_case[:1500]}

## 辩论过程
{debate_history[:2000]}

## 你的任务
作为研究总监，基于以上多空辩论，做出最终的投资研判。
请输出 JSON 格式。
"""

        try:
            response = self.llm.complete(
                prompt=prompt,
                system_prompt=system_prompt,
            )

            # 尝试解析 JSON
            import json
            import re

            # 提取 JSON 块
            json_match = re.search(
                r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL
            )
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                # 尝试直接解析
                data = json.loads(response)

            return {
                "judgment": data.get("judgment", "研判失败"),
                "confidence": int(data.get("confidence", 50)),
                "recommendation": data.get("recommendation", "持有"),
                "key_factors": data.get("key_factors", []),
                "risk_reminder": data.get("risk_reminder", ""),
            }
        except Exception as e:
            logger.error(f"综合研判失败: {e}")
            return {
                "judgment": f"研判失败: {e}",
                "confidence": 50,
                "recommendation": "持有",
                "key_factors": [],
                "risk_reminder": "研判过程出错，建议谨慎决策",
            }
