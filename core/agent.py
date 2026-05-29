"""Agent 主循环与工具路由模块。

实现 Agent 决策逻辑，根据任务类型自动选择检索/计算/联网工具。
新增：资源导入、思维模式管理、冲突消解集成。
"""

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from core.analyzer import AnalysisError, EventAnalyzer
from core.conflict_resolver import ConflictResolver, Conclusion
from core.dynamic_analyzer import AnalysisHorizon, DynamicAnalyzer
from core.llm_provider import BaseLLM, LLMFactory
from core.rag_pipeline import RAGPipeline
from data.collector import DataCollector
from knowledge.resource_classifier import ResourceClassifier
from knowledge.thinking_models import ThinkingModelExtractor, ThinkingModelStore
from utils.logger import get_logger
from utils.validators import validate_text_input

logger = get_logger()


class AgentError(Exception):
    """Agent 异常。"""

    pass


class ResultCache:
    """分析结果缓存。

    基于事件文本哈希的短期缓存，避免相同事件重复分析。
    """

    def __init__(
        self,
        cache_db_path: str | None = None,
        default_ttl: int = 1800,
    ) -> None:
        """初始化缓存。

        Args:
            cache_db_path: 数据库路径，默认 ~/.cache/finsage/result_cache.db。
            default_ttl: 默认过期时间（秒），默认 30 分钟。
        """
        if cache_db_path is None:
            cache_db_path = Path.home() / ".cache/finsage/result_cache.db"
        self._db_path = Path(cache_db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_ttl = default_ttl
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        """初始化数据库。"""
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS result_cache (
                    text_hash TEXT PRIMARY KEY,
                    result TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
            """)
            conn.commit()

    @staticmethod
    def _compute_hash(text: str) -> str:
        """计算文本哈希。"""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def get(self, event_text: str) -> dict[str, Any] | None:
        """获取缓存结果。"""
        text_hash = self._compute_hash(event_text)
        now = time.time()

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    row = conn.execute(
                        "SELECT result, expires_at FROM result_cache WHERE text_hash = ?",
                        (text_hash,),
                    ).fetchone()

                    if row is None:
                        return None

                    result, expires_at = row
                    if expires_at < now:
                        conn.execute("DELETE FROM result_cache WHERE text_hash = ?", (text_hash,))
                        conn.commit()
                        return None

                    logger.debug("分析结果缓存命中")
                    return json.loads(result)
            except Exception as e:
                logger.warning(f"结果缓存读取失败: {e}")
                return None

    def set(self, event_text: str, result: dict[str, Any], ttl: int | None = None) -> None:
        """写入缓存。"""
        text_hash = self._compute_hash(event_text)
        ttl = ttl or self._default_ttl
        now = time.time()

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO result_cache (text_hash, result, created_at, expires_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (text_hash, json.dumps(result, ensure_ascii=False), now, now + ttl),
                    )
                    conn.commit()
                    logger.debug("分析结果已缓存")
            except Exception as e:
                logger.warning(f"结果缓存写入失败: {e}")

    def clear(self) -> int:
        """清空缓存。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute("DELETE FROM result_cache")
                    conn.commit()
                    return cursor.rowcount
            except Exception:
                return 0


class EventAnalysisAgent:
    """A 股事件分析 Agent。

    整合数据检索、知识库查询和 LLM 推理，输出结构化分析结果。
    新增：资源分类导入、思维模式管理、冲突检测。
    """

    def __init__(
        self,
        llm: BaseLLM | None = None,
        analyzer: EventAnalyzer | None = None,
        data_collector: DataCollector | None = None,
        rag_pipeline: RAGPipeline | None = None,
        resource_classifier: ResourceClassifier | None = None,
        thinking_model_store: ThinkingModelStore | None = None,
        conflict_resolver: ConflictResolver | None = None,
        use_result_cache: bool = True,
    ) -> None:
        """初始化 Agent。

        Args:
            llm: LLM 实例。
            analyzer: 事件分析器实例。
            data_collector: 数据采集器实例。
            rag_pipeline: RAG 流程实例。
            resource_classifier: 资源分类器。
            thinking_model_store: 思维模式存储。
            conflict_resolver: 冲突消解器。
            use_result_cache: 是否启用结果缓存。
        """
        self.llm = llm or LLMFactory.create()
        self.analyzer = analyzer or EventAnalyzer(llm=self.llm)
        self.collector = data_collector or DataCollector()
        self.rag = rag_pipeline or RAGPipeline()
        self.classifier = resource_classifier or ResourceClassifier(llm=self.llm)
        self.thinking_store = thinking_model_store or ThinkingModelStore()
        self.conflict_resolver = conflict_resolver or ConflictResolver()
        self.dynamic = DynamicAnalyzer()
        self._result_cache = ResultCache() if use_result_cache else None

    def analyze_event(
        self,
        event_text: str,
        use_rag: bool = True,
        horizon: AnalysisHorizon | None = None,
    ) -> dict[str, Any]:
        """分析单个事件。

        Args:
            event_text: 新闻/公告文本。
            use_rag: 是否启用 RAG 检索增强。
            horizon: 分析时间周期，为 None 时自动检测。

        Returns:
            包含分析结果和元数据的字典。
        """
        start_time = time.time()

        try:
            # 输入验证
            cleaned_text = validate_text_input(event_text)
        except Exception as e:
            raise AgentError(f"输入验证失败: {e}")

        # 尝试从缓存获取
        if self._result_cache is not None:
            cached = self._result_cache.get(cleaned_text)
            if cached is not None:
                logger.info("分析结果缓存命中，跳过分析")
                cached["from_cache"] = True
                cached["elapsed_seconds"] = round(time.time() - start_time, 2)
                return cached

        logger.info(f"Agent 开始分析事件 ({len(cleaned_text)} 字符)")

        try:
            # 执行分析（传入时间周期）
            result = self.analyzer.analyze(cleaned_text, horizon=horizon)

            # 格式化输出
            formatted = self.analyzer.format_output(result)

            elapsed = time.time() - start_time
            logger.info(f"Agent 分析完成，耗时 {elapsed:.2f} 秒")

            response = {
                "success": True,
                "result": result,
                "formatted_output": formatted,
                "elapsed_seconds": round(elapsed, 2),
                "strategy": result.get("strategy"),
                "horizon": result.get("horizon"),
                "disclaimer": "本分析仅供参考，不构成投资建议。投资有风险，入市需谨慎。",
            }

            # 写入缓存
            if self._result_cache is not None:
                self._result_cache.set(cleaned_text, response)

            return response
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
        """批量分析多个事件（串行）。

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

    async def async_analyze_event(
        self,
        event_text: str,
        use_rag: bool = True,
        horizon: Any | None = None,
    ) -> dict[str, Any]:
        """异步分析单个事件。

        在事件循环中执行分析，不阻塞其他任务。

        Args:
            event_text: 新闻/公告文本。
            use_rag: 是否启用 RAG 检索增强。
            horizon: 分析时间周期。

        Returns:
            包含分析结果和元数据的字典。
        """
        loop = asyncio.get_event_loop()
        # 在线程池中执行同步的 analyze_event
        return await loop.run_in_executor(
            None, self.analyze_event, event_text, use_rag, horizon
        )

    async def batch_analyze_async(
        self,
        event_texts: list[str],
        max_concurrency: int = 5,
        use_rag: bool = True,
    ) -> list[dict[str, Any]]:
        """批量异步分析多个事件。

        使用 asyncio.gather 并发执行，控制并发数避免 API 限流。

        Args:
            event_texts: 事件文本列表。
            max_concurrency: 最大并发数（默认 5）。
            use_rag: 是否启用 RAG 检索增强。

        Returns:
            分析结果列表（与输入顺序一致）。
        """
        semaphore = asyncio.Semaphore(max_concurrency)

        async def analyze_with_limit(text: str, index: int) -> dict[str, Any]:
            async with semaphore:
                logger.info(f"异步分析进度: {index + 1}/{len(event_texts)}")
                result = await self.async_analyze_event(text, use_rag=use_rag)
                return result

        tasks = [
            analyze_with_limit(text, i)
            for i, text in enumerate(event_texts)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理异常
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"第 {i + 1} 个事件分析失败: {result}")
                processed_results.append({
                    "success": False,
                    "error": str(result),
                    "formatted_output": f"分析失败: {result}",
                })
            else:
                processed_results.append(result)

        return processed_results

    def import_resource(
        self,
        text: str,
        source: str = "",
        resource_type: str = "text",
    ) -> dict[str, Any]:
        """导入外部资源，自动分类并索引。

        Args:
            text: 资源文本内容。
            source: 来源标识。
            resource_type: 资源类型（text/video/audio）。

        Returns:
            导入结果。
        """
        try:
            # 1. 分类与特征提取
            processed = self.classifier.process_resource(
                text=text,
                source=source,
                resource_type=resource_type,
            )

            # 2. 提取思维模式
            extractor = ThinkingModelExtractor(llm=self.llm)
            models = extractor.extract(text, source=source)

            # 3. 保存思维模式
            saved_models = []
            for model in models:
                model.version = self.thinking_store.get_next_version(model.name)
                self.thinking_store.save(model)
                saved_models.append({
                    "name": model.name,
                    "version": model.version,
                })

            # 4. 索引到向量库
            from knowledge.indexer import DocumentIndexer
            indexer = DocumentIndexer()
            indexer.index_document(
                text=processed["text"],
                metadata=processed["metadata"],
            )

            return {
                "success": True,
                "classification": processed["classification"],
                "features": processed["features"],
                "thinking_models": saved_models,
                "source": source,
            }
        except Exception as e:
            logger.error(f"资源导入失败: {e}")
            return {
                "success": False,
                "error": str(e),
            }

    def export_results(
        self,
        results: list[dict[str, Any]],
        output_path: str,
        format: str = "json",
    ) -> str:
        """导出批量分析结果。

        Args:
            results: 分析结果列表。
            output_path: 输出文件路径。
            format: 导出格式（json/csv/md）。

        Returns:
            输出文件路径。
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        elif format == "csv":
            import csv

            with open(path, "w", encoding="utf-8", newline="") as f:
                if results:
                    # 收集所有可能的字段
                    all_fields = set()
                    for r in results:
                        all_fields.update(r.keys())
                    fieldnames = sorted(all_fields)

                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for r in results:
                        # 将嵌套字典转为字符串
                        flat = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()}
                        writer.writerow(flat)
        elif format == "md":
            lines = ["# 批量分析结果\n"]
            for i, r in enumerate(results, 1):
                lines.append(f"## 分析 {i}\n")
                lines.append(f"- 成功: {r.get('success', False)}")
                lines.append(f"- 耗时: {r.get('elapsed_seconds', 0)} 秒")
                if r.get("success"):
                    lines.append(f"\n{r.get('formatted_output', '')}")
                else:
                    lines.append(f"\n错误: {r.get('error', '未知错误')}")
                lines.append("\n---\n")
            path.write_text("\n".join(lines), encoding="utf-8")
        else:
            raise AgentError(f"不支持的导出格式: {format}（支持: json, csv, md）")

        logger.info(f"分析结果已导出: {path} (格式: {format})")
        return str(path)

    def health_check(self) -> dict[str, Any]:
        """Agent 健康检查。

        Returns:
            各组件状态字典。
        """
        status = {
            "llm": False,
            "rag": False,
            "data_collector": False,
            "resource_classifier": False,
            "thinking_models": False,
        }

        # 检查 LLM
        try:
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

        # 检查资源分类器
        try:
            test_result = self.classifier.classify_by_keywords("央行降准")
            status["resource_classifier"] = test_result["category"] == "macro"
        except Exception as e:
            logger.warning(f"资源分类器健康检查失败: {e}")

        # 检查思维模式存储
        try:
            _ = self.thinking_store.list_all()
            status["thinking_models"] = True
        except Exception as e:
            logger.warning(f"思维模式存储健康检查失败: {e}")

        status["overall"] = status["llm"] and status["rag"]
        return status
