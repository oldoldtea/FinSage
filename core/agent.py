"""Agent 主循环与工具路由模块。

实现 Agent 决策逻辑，根据任务类型自动选择检索/计算/联网工具。
"""

import time
from typing import Any

from core.analyzer import AnalysisError, EventAnalyzer
from core.llm_provider import BaseLLM, LLMFactory
from core.rag_pipeline import RAGPipeline
from data.collector import DataCollector
from utils.logger import get_logger
from utils.validators import validate_text_input

logger = get_logger()


class AgentError(Exception):
    """Agent 异常。"""

    pass


class EventAnalysisAgent:
    """A 股事件分析 Agent。

    整合数据检索、知识库查询和 LLM 推理，输出结构化分析结果。
    """

    def __init__(
        self,
        llm: BaseLLM | None = None,
        analyzer: EventAnalyzer | None = None,
        data_collector: DataCollector | None = None,
        rag_pipeline: RAGPipeline | None = None,
    ) -> None:
        """初始化 Agent。

        Args:
            llm: LLM 实例。
            analyzer: 事件分析器实例。
            data_collector: 数据采集器实例。
            rag_pipeline: RAG 流程实例。
        """
        self.llm = llm or LLMFactory.create()
        self.analyzer = analyzer or EventAnalyzer(llm=self.llm)
        self.collector = data_collector or DataCollector()
        self.rag = rag_pipeline or RAGPipeline()

    def analyze_event(self, event_text: str, use_rag: bool = True) -> dict[str, Any]:
        """分析单个事件。

        Args:
            event_text: 新闻/公告文本。
            use_rag: 是否启用 RAG 检索增强。

        Returns:
            包含分析结果和元数据的字典。
        """
        start_time = time.time()

        try:
            # 输入验证
            cleaned_text = validate_text_input(event_text)
        except Exception as e:
            raise AgentError(f"输入验证失败: {e}")

        logger.info(f"Agent 开始分析事件 ({len(cleaned_text)} 字符)")

        try:
            # 执行分析
            result = self.analyzer.analyze(cleaned_text)

            # 格式化输出
            formatted = self.analyzer.format_output(result)

            elapsed = time.time() - start_time
            logger.info(f"Agent 分析完成，耗时 {elapsed:.2f} 秒")

            return {
                "success": True,
                "result": result,
                "formatted_output": formatted,
                "elapsed_seconds": round(elapsed, 2),
                "disclaimer": "本分析仅供参考，不构成投资建议。投资有风险，入市需谨慎。",
            }
        except AnalysisError as e:
            logger.error(f"分析过程出错: {e}")
            return {
                "success": False,
                "error": str(e),
                "formatted_output": f"分析失败: {e}",
                "elapsed_seconds": round(time.time() - start_time, 2),
            }
        except Exception as e:
            logger.error(f"Agent 未预期错误: {e}")
            return {
                "success": False,
                "error": f"系统错误: {e}",
                "formatted_output": f"系统错误: {e}",
                "elapsed_seconds": round(time.time() - start_time, 2),
            }

    def analyze_with_context(
        self,
        event_text: str,
        stock_code: str | None = None,
    ) -> dict[str, Any]:
        """结合行情数据的增强分析。

        Args:
            event_text: 事件文本。
            stock_code: 相关股票代码（可选）。

        Returns:
            包含行情数据和分析结果的字典。
        """
        start_time = time.time()
        context_data = {}

        # 获取相关行情
        if stock_code:
            try:
                quote = self.collector.get_realtime_quote(stock_code)
                context_data["quote"] = quote
                logger.info(f"已获取 {stock_code} 行情数据")
            except Exception as e:
                logger.warning(f"获取行情失败: {e}")
                context_data["quote_error"] = str(e)

        # 执行分析
        analysis_result = self.analyze_event(event_text)

        # 合并结果
        result = {
            **analysis_result,
            "context": context_data,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }

        return result

    def batch_analyze(self, event_texts: list[str]) -> list[dict[str, Any]]:
        """批量分析多个事件。

        Args:
            event_texts: 事件文本列表。

        Returns:
            分析结果列表。
        """
        results = []
        for i, text in enumerate(event_texts, 1):
            logger.info(f"批量分析进度: {i}/{len(event_texts)}")
            result = self.analyze_event(text)
            results.append(result)
        return results

    def health_check(self) -> dict[str, Any]:
        """Agent 健康检查。

        Returns:
            各组件状态字典。
        """
        status = {
            "llm": False,
            "rag": False,
            "data_collector": False,
        }

        # 检查 LLM
        try:
            # 尝试一个简单的调用
            _ = self.llm.complete("测试", max_tokens=10)
            status["llm"] = True
        except Exception as e:
            logger.warning(f"LLM 健康检查失败: {e}")

        # 检查 RAG
        try:
            stats = self.rag.vector_store.get_collection_stats()
            status["rag"] = True
            status["vector_db_stats"] = stats
        except Exception as e:
            logger.warning(f"RAG 健康检查失败: {e}")

        # 检查数据采集器
        try:
            status["data_collector"] = len(self.collector._sources) > 0
            status["data_sources"] = [s.name for s in self.collector._sources]
        except Exception as e:
            logger.warning(f"数据采集器健康检查失败: {e}")

        status["overall"] = status["llm"] and status["rag"]
        return status
