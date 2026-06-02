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
from core.verification import PredictionExtractor, VerificationStore
from data.collector import DataCollector
from data.result_store import AnalysisResult, ResultStore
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
            from config import settings
            cache_db_path = settings.get_db_path("result_cache.db")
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
        result_store: ResultStore | None = None,
        use_result_cache: bool = True,
        auto_save_results: bool = True,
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
            result_store: 分析结果存储实例。
            use_result_cache: 是否启用结果缓存。
            auto_save_results: 是否自动保存分析结果到 ResultStore。
        """
        self.llm = llm or LLMFactory.create()
        self.analyzer = analyzer or EventAnalyzer(llm=self.llm)
        self.collector = data_collector or DataCollector()
        self.rag = rag_pipeline or RAGPipeline()
        self.classifier = resource_classifier or ResourceClassifier(llm=self.llm)
        self.thinking_store = thinking_model_store or ThinkingModelStore()
        self.conflict_resolver = conflict_resolver or ConflictResolver()
        self.result_store = result_store or ResultStore()
        self.dynamic = DynamicAnalyzer()
        self._result_cache = ResultCache() if use_result_cache else None
        self._auto_save = auto_save_results
        self._prediction_extractor = PredictionExtractor()

        # 认知迭代引擎
        self._init_cognitive_iterator()

    def analyze_event(
        self,
        event_text: str,
        use_rag: bool = True,
        horizon: AnalysisHorizon | None = None,
        stock_code: str = "",
    ) -> dict[str, Any]:
        """分析单个事件。

        Args:
            event_text: 新闻/公告文本。
            use_rag: 是否启用 RAG 检索增强。
            horizon: 分析时间周期，为 None 时自动检测。
            stock_code: 相关股票代码（用于结果保存）。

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
            # 执行分析（传入时间周期、RAG 开关和股票代码）
            result = self.analyzer.analyze(cleaned_text, horizon=horizon, use_rag=use_rag, stock_code=stock_code)

            # 格式化输出
            formatted = self.analyzer.format_output(result)

            elapsed = time.time() - start_time
            logger.info(f"Agent 分析完成，耗时 {elapsed:.2f} 秒")

            # 【新增】自动保存分析结果到 ResultStore
            result_id = ""
            if self._auto_save:
                result_id = self._save_analysis_result(
                    cleaned_text, result, elapsed, stock_code=stock_code
                )

            # 【新增】提取并保存预测信号用于后续验证
            self._extract_and_save_predictions(result, result_id)

            response = {
                "success": True,
                "result": result,
                "formatted_output": formatted,
                "elapsed_seconds": round(elapsed, 2),
                "strategy": result.get("strategy"),
                "horizon": result.get("horizon"),
                "result_id": result_id,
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

        # 执行分析（传入股票代码用于结果保存）
        analysis_result = self.analyze_event(event_text, stock_code=stock_code)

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

    def _save_analysis_result(
        self,
        event_text: str,
        result: dict[str, Any],
        elapsed: float,
        stock_code: str = "",
    ) -> str:
        """保存分析结果到 ResultStore。

        Args:
            event_text: 事件文本。
            result: 分析结果字典。
            elapsed: 分析耗时。
            stock_code: 相关股票代码。

        Returns:
            保存的分析结果 ID。
        """
        try:
            analysis_result = AnalysisResult(
                event_text=event_text,
                sentiment=result.get("sentiment", "中性"),
                confidence=result.get("confidence", 0.0),
                horizon=result.get("horizon", "unknown"),
                stock_code=stock_code,
                strategy=result.get("strategy"),
                logic=result.get("logic"),
                impact=result.get("impact"),
                uncertainty=result.get("uncertainty"),
                thinking_models=result.get("thinking_models"),
                raw_result=result,
                elapsed_seconds=round(elapsed, 2),
            )
            self.result_store.save(analysis_result)
            logger.debug(f"分析结果已保存: {analysis_result.result_id}")
            return analysis_result.result_id
        except Exception as e:
            logger.warning(f"自动保存分析结果失败: {e}")
            return ""

    def _extract_and_save_predictions(
        self, result: dict[str, Any], result_id: str = ""
    ) -> None:
        """提取预测信号并保存到验证存储。

        Args:
            result: 分析结果字典。
            result_id: 关联的分析结果 ID。
        """
        try:
            predictions = self._prediction_extractor.extract_all(result)
            if not result_id:
                logger.debug(f"预测信号已提取（无 result_id，跳过保存）: {predictions}")
                return

            direction_pred = predictions.get("direction_prediction")
            if not direction_pred:
                logger.debug("未提取到方向预测信号，跳过保存")
                return

            # 保存到验证存储（待验证状态）
            vstore = VerificationStore()
            sector_pred = predictions.get("sector_prediction") or {}
            event_text = result.get("event_summary", "")

            # 构建待验证的预测记录
            from core.verification import (
                Direction,
                DirectionPrediction,
                VerificationResult,
                VerificationStatus,
            )

            pred = DirectionPrediction(
                direction=Direction(
                    direction_pred["direction"]
                    if direction_pred["direction"] != "unknown"
                    else "neutral"
                ),
                confidence=direction_pred.get("confidence", 0.5),
                time_horizon=direction_pred.get("time_horizon", "unknown"),
            )
            pending = VerificationResult(
                status=VerificationStatus.PENDING,
                predicted_direction=pred.direction,
                actual_direction=Direction.UNKNOWN,
                details=f"等待验证，时间窗口: {pred.time_horizon}",
            )

            vstore.save(
                result_id=result_id,
                event_text=event_text,
                prediction=direction_pred,
                verification=pending,
                predicted_sectors=sector_pred.get("sectors", []),
            )
            logger.debug(f"预测信号已保存到验证存储: {result_id}")
        except Exception as e:
            logger.warning(f"提取预测信号失败: {e}")

    def _init_cognitive_iterator(self) -> None:
        """初始化认知迭代引擎（延迟加载，避免循环导入）。"""
        try:
            from core.cognitive_iterator import CognitiveIterator

            self._cognitive_iterator = CognitiveIterator(
                result_store=self.result_store,
                thinking_model_store=self.thinking_store,
                conflict_resolver=self.conflict_resolver,
            )
            logger.info("认知迭代引擎已集成到 Agent")
        except Exception as e:
            logger.warning(f"认知迭代引擎初始化失败: {e}")
            self._cognitive_iterator = None

    def verify_analysis(
        self,
        result_id: str,
        actual_direction: str,
        actual_return: float = 0.0,
    ) -> dict[str, Any]:
        """对历史分析结果进行人工验证。

        验证完成后自动触发认知迭代（如启用）。

        Args:
            result_id: 分析结果 ID。
            actual_direction: 实际方向（bullish/bearish/neutral）。
            actual_return: 实际收益率。

        Returns:
            验证结果（含迭代结果）。
        """
        from core.verification import Direction, MarketVerifier, VerificationResult, VerificationStatus

        try:
            # 获取历史分析结果
            analysis_result = self.result_store.get(result_id)
            if not analysis_result:
                return {"success": False, "error": f"未找到分析结果: {result_id}"}

            # 提取预测信号
            predictions = self._prediction_extractor.extract_all(analysis_result.raw_result)
            direction_pred = predictions.get("direction_prediction") if predictions else None

            if not direction_pred:
                return {"success": False, "error": "无法提取预测信号"}

            # 创建预测对象
            pred = Direction(
                direction_pred["direction"]
                if direction_pred["direction"] != "unknown"
                else "neutral"
            )
            prediction = type("obj", (object,), {
                "direction": pred,
                "confidence": direction_pred.get("confidence", 0.5),
                "time_horizon": direction_pred.get("time_horizon", "unknown"),
            })()

            # 执行验证
            actual = Direction(actual_direction)
            verifier = MarketVerifier()
            verification = verifier.verify_with_manual_input(
                prediction, actual, actual_return
            )

            # 保存验证结果
            vstore = VerificationStore()
            sector_pred = predictions.get("sector_prediction") or {}
            vstore.save(
                result_id=result_id,
                event_text=analysis_result.event_text,
                prediction=direction_pred,
                verification=verification,
                stock_code=analysis_result.stock_code,
                predicted_sectors=sector_pred.get("sectors", []),
            )

            # 【认知迭代】验证后自动触发迭代
            iteration_result = None
            if self._cognitive_iterator and self._cognitive_iterator.auto_iterate:
                iteration_result = self._cognitive_iterator.iterate(result_id)
                logger.info(f"认知迭代完成: {result_id}")

            result = {
                "success": True,
                "result_id": result_id,
                "predicted": direction_pred["direction"],
                "actual": actual_direction,
                "status": verification.status.value,
                "actual_return": actual_return,
                "details": verification.details,
            }
            if iteration_result:
                result["cognitive_iteration"] = iteration_result

            return result
        except Exception as e:
            logger.error(f"验证分析结果失败: {e}")
            return {"success": False, "error": str(e)}

    def run_cognitive_iteration(self, result_id: str | None = None) -> dict[str, Any]:
        """手动触发认知迭代。

        Args:
            result_id: 指定分析结果 ID，为 None 时执行批量迭代。

        Returns:
            迭代结果。
        """
        if not self._cognitive_iterator:
            return {"success": False, "error": "认知迭代引擎未初始化"}

        if result_id:
            return self._cognitive_iterator.iterate(result_id)
        return self._cognitive_iterator.batch_iterate()

    def get_cognitive_iteration_stats(self) -> dict[str, Any]:
        """获取认知迭代统计信息。"""
        if not self._cognitive_iterator:
            return {"error": "认知迭代引擎未初始化"}
        return self._cognitive_iterator.get_iteration_stats()

    def get_analysis_history(
        self,
        sentiment: str | None = None,
        horizon: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """获取分析历史。

        Args:
            sentiment: 按情感过滤。
            horizon: 按时间周期过滤。
            limit: 最大数量。

        Returns:
            分析历史列表。
        """
        try:
            results = self.result_store.query(
                sentiment=sentiment,
                horizon=horizon,
                limit=limit,
            )
            return [r.to_dict() for r in results]
        except Exception as e:
            logger.error(f"获取分析历史失败: {e}")
            return []

    def get_verification_stats(self, horizon: str | None = None) -> dict[str, Any]:
        """获取验证统计信息。

        Args:
            horizon: 按时间周期过滤。

        Returns:
            统计字典。
        """
        from core.verification import VerificationStore

        try:
            vstore = VerificationStore()
            return vstore.get_stats(time_horizon=horizon)
        except Exception as e:
            logger.error(f"获取验证统计失败: {e}")
            return {"error": str(e)}

    def export_all_data(self, output_dir: str) -> dict[str, Any]:
        """导出所有数据到指定目录。

        Args:
            output_dir: 输出目录路径。

        Returns:
            导出结果汇总。
        """
        from pathlib import Path

        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        exports: dict[str, str] = {}
        try:
            path = output / "results.json"
            count = self.result_store.export_to_json(str(path))
            exports["results"] = f"{path} ({count} 条)"
        except Exception as e:
            exports["results"] = f"失败: {e}"

        try:
            from core.verification import VerificationStore

            vstore = VerificationStore()
            path = output / "verifications.json"
            count = vstore.export_to_json(str(path))
            exports["verifications"] = f"{path} ({count} 条)"
        except Exception as e:
            exports["verifications"] = f"失败: {e}"

        try:
            from core.cognitive_iterator import IterationLogStore, StrategyEvolutionStore

            it_store = IterationLogStore()
            path = output / "iteration_logs.json"
            count = it_store.export_to_json(str(path))
            exports["iteration_logs"] = f"{path} ({count} 条)"

            se_store = StrategyEvolutionStore()
            path = output / "strategy_evolution.json"
            count = se_store.export_to_json(str(path))
            exports["strategy_evolution"] = f"{path} ({count} 条)"
        except Exception as e:
            exports["cognitive_iteration"] = f"失败: {e}"

        try:
            from core.conflict_resolver import ConclusionStore

            cstore = ConclusionStore()
            path = output / "conclusions.json"
            count = cstore.export_to_json(str(path))
            exports["conclusions"] = f"{path} ({count} 条)"
        except Exception as e:
            exports["conclusions"] = f"失败: {e}"

        return {
            "success": True,
            "output_dir": str(output),
            "exports": exports,
        }

    def import_all_data(self, input_dir: str) -> dict[str, Any]:
        """从指定目录导入所有数据。

        Args:
            input_dir: 输入目录路径。

        Returns:
            导入结果汇总。
        """
        from pathlib import Path

        input_path = Path(input_dir)
        imports: dict[str, str] = {}

        files = {
            "results": ("results.json", self.result_store),
            "verifications": ("verifications.json", None),
            "iteration_logs": ("iteration_logs.json", None),
            "strategy_evolution": ("strategy_evolution.json", None),
            "conclusions": ("conclusions.json", None),
        }

        for key, (filename, store) in files.items():
            filepath = input_path / filename
            if not filepath.exists():
                imports[key] = "文件不存在，跳过"
                continue
            try:
                if key == "results":
                    count = self.result_store.import_from_json(str(filepath))
                elif key == "verifications":
                    from core.verification import VerificationStore

                    count = VerificationStore().import_from_json(str(filepath))
                elif key == "iteration_logs":
                    from core.cognitive_iterator import IterationLogStore

                    count = IterationLogStore().import_from_json(str(filepath))
                elif key == "strategy_evolution":
                    from core.cognitive_iterator import StrategyEvolutionStore

                    count = StrategyEvolutionStore().import_from_json(str(filepath))
                elif key == "conclusions":
                    from core.conflict_resolver import ConclusionStore

                    count = ConclusionStore().import_from_json(str(filepath))
                else:
                    count = 0
                imports[key] = f"{count} 条"
            except Exception as e:
                imports[key] = f"失败: {e}"

        return {
            "success": True,
            "input_dir": str(input_path),
            "imports": imports,
        }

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
