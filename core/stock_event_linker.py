"""事件与股票关联性分析模块。

判断输入事件与指定股票之间的关联程度，并给出关联理由。
"""

from typing import Any

from core.llm_provider import BaseLLM, LLMFactory
from utils.logger import get_logger

logger = get_logger()


class StockEventLinker:
    """事件-股票关联性分析器。"""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        """初始化。

        Args:
            llm: LLM 实例。
        """
        self.llm = llm or LLMFactory.create()

    def analyze_linkage(
        self,
        event_text: str,
        stock_code: str,
        stock_name: str = "",
        stock_business: str = "",
    ) -> dict[str, Any]:
        """分析事件与股票的关联性。

        Args:
            event_text: 事件文本。
            stock_code: 股票代码。
            stock_name: 股票名称（可选）。
            stock_business: 主营业务（可选）。

        Returns:
            {
                "is_related": bool,       # 是否直接关联
                "relevance_score": float,  # 关联度 0-1
                "reasoning": str,          # 关联理由
                "relevant_stocks": list,   # 推荐的相关股票列表
                "analysis_type": str,     # "direct" | "indirect" | "unrelated"
            }
        """
        system_prompt = """你是一位专业的 A 股行业研究员。请分析给定事件与指定股票的关联性。

分析要求：
1. 判断事件是否直接影响该股票的业务、供应链、竞争格局或市场情绪
2. 给出关联度评分（0-1，1 表示直接强关联）
3. 如果关联度低，推荐 3-5 只与该事件最相关的 A 股股票（含代码和理由）
4. 只输出 JSON 格式，不要其他解释

输出格式：
{
  "is_related": true/false,
  "relevance_score": 0.0-1.0,
  "reasoning": "关联理由（100字以内）",
  "analysis_type": "direct/indirect/unrelated",
  "relevant_stocks": [
    {"code": "600519", "name": "贵州茅台", "reason": "理由"}
  ]
}"""

        stock_info = f"股票代码: {stock_code}"
        if stock_name:
            stock_info += f"，名称: {stock_name}"
        if stock_business:
            stock_info += f"，主营业务: {stock_business}"

        prompt = f"【事件】\n{event_text}\n\n【待分析股票】\n{stock_info}\n\n请分析该事件与这只股票的关联性。"

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            parsed = self._parse_json_response(response)

            return {
                "is_related": parsed.get("is_related", False),
                "relevance_score": float(parsed.get("relevance_score", 0)),
                "reasoning": parsed.get("reasoning", ""),
                "analysis_type": parsed.get("analysis_type", "unrelated"),
                "relevant_stocks": parsed.get("relevant_stocks", []),
            }
        except Exception as e:
            logger.error(f"关联性分析失败: {e}")
            return {
                "is_related": False,
                "relevance_score": 0.0,
                "reasoning": f"分析失败: {e}",
                "analysis_type": "unrelated",
                "relevant_stocks": [],
            }

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        """解析 JSON 响应。"""
        import json
        import re

        # 预处理
        text = response.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = re.sub(r",(\s*[}\]])", r"\1", text)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 提取代码块
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # 提取任意 JSON
        match = re.search(r"(\{.*\})", response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        return {"raw_response": response}
