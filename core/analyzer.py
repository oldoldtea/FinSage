"""事件分析核心算法模块。

实现事件定性、逻辑拆解、影响推演和不确定性量化的核心分析逻辑。
"""

import json
import re
from typing import Any

from core.llm_provider import BaseLLM, LLMFactory
from core.rag_pipeline import RAGPipeline
from utils.logger import get_logger

logger = get_logger()


class AnalysisError(Exception):
    """分析异常。"""

    pass


class EventAnalyzer:
    """A 股事件分析器。

    对输入的新闻/公告文本进行结构化分析，输出事件定性、逻辑拆解、影响推演。
    """

    def __init__(
        self,
        llm: BaseLLM | None = None,
        rag_pipeline: RAGPipeline | None = None,
    ) -> None:
        """初始化分析器。

        Args:
            llm: LLM 实例，为 None 时自动创建。
            rag_pipeline: RAG 流程实例，为 None 时自动创建。
        """
        self.llm = llm or LLMFactory.create()
        self.rag = rag_pipeline or RAGPipeline()

    def analyze(self, event_text: str) -> dict[str, Any]:
        """执行完整的事件分析。

        Args:
            event_text: 新闻/公告文本。

        Returns:
            结构化分析结果字典。
        """
        logger.info(f"开始分析事件: {event_text[:100]}...")

        try:
            # 1. 事件定性
            classification = self._classify_event(event_text)

            # 2. 逻辑拆解
            logic = self._analyze_logic(event_text)

            # 3. 影响推演
            impact = self._predict_impact(event_text)

            # 4. 不确定性量化
            uncertainty = self._assess_uncertainty(event_text)

            result = {
                "event_summary": classification.get("summary", ""),
                "sentiment": classification.get("sentiment", "中性"),
                "confidence": classification.get("confidence", 0.5),
                "logic": logic,
                "impact": impact,
                "uncertainty": uncertainty,
                "raw_text": event_text,
            }

            logger.info("事件分析完成")
            return result
        except Exception as e:
            logger.error(f"事件分析失败: {e}")
            raise AnalysisError(f"分析失败: {e}")

    def _classify_event(self, event_text: str) -> dict[str, Any]:
        """事件定性分析。

        判断事件是利好/利空/中性，并给出置信度。

        Args:
            event_text: 事件文本。

        Returns:
            包含 summary、sentiment、confidence 的字典。
        """
        system_prompt = """你是一位专业的 A 股金融分析师。请对给定的新闻/公告进行事件定性分析。

要求：
1. 用一句话概括事件核心性质
2. 判断是利好、利空还是中性
3. 给出置信度评分（0-100%）
4. 只输出 JSON 格式，不要其他解释

输出格式：
{
  "summary": "一句话概括",
  "sentiment": "利好|利空|中性",
  "confidence": 0.85
}"""

        prompt = f"请分析以下 A 股相关事件：\n\n{event_text}"

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            return self._parse_json_response(response)
        except Exception as e:
            logger.error(f"事件定性失败: {e}")
            return {
                "summary": "分析失败",
                "sentiment": "中性",
                "confidence": 0.0,
            }

    def _analyze_logic(self, event_text: str) -> dict[str, str]:
        """逻辑拆解分析。

        从直接影响、间接传导、资金面三个维度拆解。

        Args:
            event_text: 事件文本。

        Returns:
            包含 direct、indirect、capital 的字典。
        """
        # 使用 RAG 检索增强
        base_prompt = """你是一位专业的 A 股金融分析师。请基于以下背景知识，对给定事件进行逻辑拆解。

背景知识：
{context}

事件：
{query}

请从以下三个维度分析：
1. 直接影响：对涉事公司/行业的直接冲击
2. 间接传导：对上下游产业链的影响
3. 资金面/情绪面：对板块热度、资金流向的预判

只输出 JSON 格式：
{
  "direct": "直接影响分析",
  "indirect": "间接传导分析",
  "capital": "资金面/情绪面分析"
}"""

        try:
            augmented_prompt = self.rag.augment_prompt(event_text, base_prompt)
            response = self.llm.complete(augmented_prompt)
            parsed = self._parse_json_response(response)
            return {
                "direct": parsed.get("direct", "暂无分析"),
                "indirect": parsed.get("indirect", "暂无分析"),
                "capital": parsed.get("capital", "暂无分析"),
            }
        except Exception as e:
            logger.error(f"逻辑拆解失败: {e}")
            return {
                "direct": "分析失败",
                "indirect": "分析失败",
                "capital": "分析失败",
            }

    def _predict_impact(self, event_text: str) -> dict[str, str]:
        """影响推演分析。

        预测短期（1-3天）和中期（1-3月）影响。

        Args:
            event_text: 事件文本。

        Returns:
            包含 short_term、medium_term 的字典。
        """
        system_prompt = """你是一位专业的 A 股金融分析师。请对给定事件进行影响推演。

要求：
1. 短期（1-3天）：大概率引发的板块异动方向
2. 中期（1-3月）：若逻辑兑现的中期影响
3. 识别关联板块
4. 只输出 JSON 格式

输出格式：
{
  "short_term": "短期影响分析",
  "medium_term": "中期影响分析",
  "related_sectors": ["板块1", "板块2"]
}"""

        prompt = f"请推演以下事件的影响：\n\n{event_text}"

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            parsed = self._parse_json_response(response)
            return {
                "short_term": parsed.get("short_term", "暂无分析"),
                "medium_term": parsed.get("medium_term", "暂无分析"),
                "related_sectors": parsed.get("related_sectors", []),
            }
        except Exception as e:
            logger.error(f"影响推演失败: {e}")
            return {
                "short_term": "分析失败",
                "medium_term": "分析失败",
                "related_sectors": [],
            }

    def _assess_uncertainty(self, event_text: str) -> dict[str, Any]:
        """不确定性量化。

        列出前提假设和潜在风险。

        Args:
            event_text: 事件文本。

        Returns:
            包含 assumptions、risks 的字典。
        """
        system_prompt = """你是一位专业的 A 股金融分析师。请对给定分析列出不确定性。

要求：
1. 前提假设：列出分析所依赖的假设条件
2. 关注风险：黑天鹅风险/需要持续跟踪的变量
3. 只输出 JSON 格式

输出格式：
{
  "assumptions": ["假设1", "假设2"],
  "risks": ["风险1", "风险2"]
}"""

        prompt = f"请评估以下事件分析的不确定性：\n\n{event_text}"

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            parsed = self._parse_json_response(response)
            return {
                "assumptions": parsed.get("assumptions", []),
                "risks": parsed.get("risks", []),
            }
        except Exception as e:
            logger.error(f"不确定性评估失败: {e}")
            return {
                "assumptions": ["评估失败"],
                "risks": ["评估失败"],
            }

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        """解析 LLM 返回的 JSON 响应。

        Args:
            response: LLM 原始响应文本。

        Returns:
            解析后的字典。
        """
        # 尝试直接解析
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # 尝试提取 JSON 代码块
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # 尝试提取任意 JSON 对象
        json_match = re.search(r"(\{.*\})", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        logger.warning(f"无法解析 JSON 响应: {response[:200]}...")
        return {"raw_response": response}

    def format_output(self, result: dict[str, Any]) -> str:
        """将分析结果格式化为标准输出。

        Args:
            result: 分析结果字典。

        Returns:
            格式化后的 Markdown 文本。
        """
        sentiment = result.get("sentiment", "中性")
        confidence = result.get("confidence", 0.0)
        logic = result.get("logic", {})
        impact = result.get("impact", {})
        uncertainty = result.get("uncertainty", {})

        lines = [
            "【事件定性】",
            result.get("event_summary", ""),
            "",
            "【利好/利空判断】",
            f"{sentiment}（置信度 {confidence:.0%}）",
            "",
            "【逻辑拆解】",
            f"1. 直接影响：{logic.get('direct', '暂无分析')}",
            f"2. 间接传导：{logic.get('indirect', '暂无分析')}",
            f"3. 资金面/情绪面：{logic.get('capital', '暂无分析')}",
            "",
            "【影响推演】",
            f"- 短期（1-3天）：{impact.get('short_term', '暂无分析')}",
            f"- 中期（1-3月）：{impact.get('medium_term', '暂无分析')}",
        ]

        related = impact.get("related_sectors", [])
        if related:
            lines.append(f"- 关联板块：{', '.join(related)}")

        lines.extend([
            "",
            "【不确定性说明】",
            "- 前提假设：",
        ])
        for assumption in uncertainty.get("assumptions", []):
            lines.append(f"  • {assumption}")

        lines.append("- 关注风险：")
        for risk in uncertainty.get("risks", []):
            lines.append(f"  • {risk}")

        return "\n".join(lines)
