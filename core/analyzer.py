"""事件分析核心算法模块。

实现事件定性、逻辑拆解、影响推演和不确定性量化的核心分析逻辑。
新增：动态分析策略、思维模式检索、冲突消解、LLM 并行调用。
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from core.agents.debate_manager import DebateManager
from core.agents.schemas import SignalOutput, SignalLevel, aggregate_signals
from core.conflict_resolver import ConflictResolver, Conclusion
from core.dynamic_analyzer import AnalysisHorizon, DynamicAnalyzer
from core.event_time_extractor import EventTimeExtractor
from core.industry_impact import IndustryImpactAssessor
from core.llm_provider import BaseLLM, LLMFactory
from core.rag_pipeline import RAGPipeline
from core.realtime_enricher import RealTimeDataEnricher
from core.stock_event_linker import StockEventLinker
from core.technical_analyzer import TechnicalAnalyzer
from knowledge.resource_classifier import ResourceClassifier
from knowledge.thinking_models import ThinkingModelExtractor, ThinkingModelStore
from utils.logger import get_logger

logger = get_logger()


class AnalysisError(Exception):
    """分析异常。"""

    pass


class EventAnalyzer:
    """A 股事件分析器。

    对输入的新闻/公告文本进行结构化分析，输出事件定性、逻辑拆解、影响推演。
    新增：动态权重调整、思维模式检索、冲突检测。
    """

    def __init__(
        self,
        llm: BaseLLM | None = None,
        rag_pipeline: RAGPipeline | None = None,
        resource_classifier: ResourceClassifier | None = None,
        thinking_model_store: ThinkingModelStore | None = None,
        conflict_resolver: ConflictResolver | None = None,
        debate_manager: DebateManager | None = None,
    ) -> None:
        """初始化分析器。

        Args:
            llm: LLM 实例，为 None 时自动创建。
            rag_pipeline: RAG 流程实例，为 None 时自动创建。
            resource_classifier: 资源分类器。
            thinking_model_store: 思维模式存储。
            conflict_resolver: 冲突消解器。
            debate_manager: 多空辩论管理器，为 None 时自动创建。
        """
        self.llm = llm or LLMFactory.create()
        self.rag = rag_pipeline or RAGPipeline()
        self.classifier = resource_classifier or ResourceClassifier(llm=self.llm)
        self.thinking_store = thinking_model_store or ThinkingModelStore()
        self.conflict_resolver = conflict_resolver or ConflictResolver()
        self.debate_manager = debate_manager or DebateManager(llm=self.llm)
        self.dynamic = DynamicAnalyzer()
        self.realtime_enricher = RealTimeDataEnricher()
        self.stock_linker = StockEventLinker(llm=self.llm)
        self.time_extractor = EventTimeExtractor()
        self.technical_analyzer = TechnicalAnalyzer()
        self.industry_assessor = IndustryImpactAssessor()

    def analyze(
        self,
        event_text: str,
        horizon: AnalysisHorizon | None = None,
        use_parallel: bool = True,
        check_conflicts: bool = True,
        use_rag: bool = True,
        stock_code: str | None = None,
    ) -> dict[str, Any]:
        """执行完整的事件分析。

        分析流程：
        1. 实时数据增强（行情、走势、新闻）
        2. 事件-股票关联性判断（如指定了股票）
        3. 事件定性 + 影响推演 + 逻辑拆解
        4. 冲突检测与消解
        5. 结果格式化

        Args:
            event_text: 新闻/公告文本。
            horizon: 分析时间周期，为 None 时自动检测。
            use_parallel: 是否启用 LLM 并行调用（默认开启）。
            check_conflicts: 是否检测与历史结论的冲突（默认开启）。
            use_rag: 是否启用 RAG 检索增强（默认开启）。
            stock_code: 指定的股票代码（优先于自动识别）。

        Returns:
            结构化分析结果字典。
        """
        logger.info(f"开始分析事件: {event_text[:100]}...")

        try:
            # 【Step 0】事件时间提取
            time_info = self.time_extractor.extract(event_text)
            event_date = time_info.get("event_date")
            logger.info(
                f"时间提取: date={time_info.get('event_date_str')}, "
                f"confidence={time_info.get('confidence'):.2f}, "
                f"needs_input={time_info.get('needs_user_input')}"
            )

            # 【Step 1】实时数据注入：行情 + 走势 + 新闻 + 公告（传入 event_date 用于时间对齐）
            enriched = self.realtime_enricher.enrich(
                event_text, stock_code=stock_code, event_date=event_date
            )
            analysis_input = enriched["enriched_text"]
            detected_stock = enriched.get("stock_code", "")
            logger.info(
                f"实时数据增强完成: stock={detected_stock}, "
                f"quote={'有' if enriched.get('quote') else '无'}, "
                f"trend={'有' if enriched.get('recent_trend') else '无'}, "
                f"technical={'有' if enriched.get('technical_analysis') else '无'}"
            )

            # 【Step 2】事件-股票关联性判断（如果指定了股票）
            linkage = None
            if detected_stock:
                linkage = self._analyze_stock_linkage(event_text, detected_stock)
                logger.info(
                    f"关联性分析: stock={detected_stock}, "
                    f"related={linkage.get('is_related')}, "
                    f"score={linkage.get('relevance_score', 0):.2f}, "
                    f"type={linkage.get('analysis_type')}"
                )

            # 【Step 3】资源分类
            resource_info = self.classifier.process_resource(
                text=analysis_input,
                source="event_analysis",
                resource_type="text",
            )

            # 【Step 4】动态策略检测
            if horizon is None:
                horizon = self.dynamic.detect_horizon(event_text)
            strategy = self.dynamic.get_strategy(horizon)

            # 【Step 5】检索相关思维模式
            thinking_models = self._retrieve_thinking_models(analysis_input)

            # 【Step 6】核心分析：定性 + 影响推演 + 不确定性
            if use_parallel:
                classification, impact, uncertainty = self._analyze_parallel(
                    analysis_input, strategy, resource_info
                )
            else:
                classification = self._classify_event(
                    analysis_input, strategy, resource_info
                )
                impact = self._predict_impact(analysis_input, strategy)
                uncertainty = self._assess_uncertainty(
                    analysis_input,
                    classification=classification,
                    logic=None,
                    impact=impact,
                )

            # 【Step 7】短线技术指标分析（基于时间对齐后的K线数据）
            technical_analysis = enriched.get("technical_analysis")

            # 【Step 8】行业影响评估
            stock_name = ""
            if detected_stock:
                try:
                    import akshare as ak
                    df = ak.stock_individual_info_em(symbol=detected_stock)
                    if not df.empty:
                        info = dict(zip(df["item"], df["value"]))
                        stock_name = info.get("股票简称", "")
                except Exception:
                    pass

            tech_score = 0.0
            if technical_analysis and "overall_score" in technical_analysis:
                tech_score = technical_analysis["overall_score"]

            industry_impact = self.industry_assessor.assess(
                event_text=event_text,
                stock_code=detected_stock,
                stock_name=stock_name,
                technical_score=tech_score,
            )

            # 【Step 9】逻辑拆解
            logic = self._analyze_logic(
                analysis_input, strategy, thinking_models, use_rag=use_rag
            )

            # 【Step 10】多空辩论（新增）
            debate_result = None
            try:
                debate_result = self.debate_manager.debate(
                    event_text=event_text,
                    classify_result=classification,
                    predict_result=impact,
                    technical_result=technical_analysis,
                    industry_result=industry_impact,
                )
                logger.info(
                    f"多空辩论完成: 建议={debate_result.recommendation}, "
                    f"置信度={debate_result.confidence}"
                )
            except Exception as e:
                logger.warning(f"多空辩论失败: {e}")

            # 【Step 11】构建结论
            new_conclusion = Conclusion(
                content=classification.get("summary", ""),
                confidence=classification.get("confidence", 0.5),
                applicable_conditions=uncertainty.get("assumptions", []),
                historical_cases=[],
                source="event_analysis",
            )

            # 【Step 12】冲突检测与消解
            conflict_analysis = None
            if check_conflicts:
                conflict_analysis = self._check_conflicts(new_conclusion)
                if conflict_analysis and conflict_analysis.get("has_conflict"):
                    new_conclusion = self._enrich_conclusion_with_conflicts(
                        new_conclusion, conflict_analysis
                    )
                if conflict_analysis is None:
                    self.conflict_resolver.save_conclusion(new_conclusion)
            else:
                self.conflict_resolver.save_conclusion(new_conclusion)

            # 【Step 13】置信度校准
            raw_confidence = classification.get("confidence", 0.5)
            calibrated_confidence = self._calibrate_confidence(
                raw_confidence=raw_confidence,
                horizon=horizon.value if horizon else "unknown",
                thinking_models=thinking_models,
            )

            result = {
                "event_summary": classification.get("summary", ""),
                "sentiment": classification.get("sentiment", "中性"),
                "confidence": calibrated_confidence,
                "raw_confidence": raw_confidence,
                "logic": logic,
                "impact": impact,
                "uncertainty": uncertainty,
                "raw_text": event_text,
                "analysis_input": analysis_input,
                "stock_code": detected_stock,
                "event_time": time_info,
                "realtime_data": {
                    "quote": enriched.get("quote"),
                    "recent_trend": enriched.get("recent_trend"),
                    "related_news": enriched.get("related_news"),
                    "announcements": enriched.get("announcements"),
                },
                "technical_analysis": technical_analysis,
                "industry_impact": industry_impact,
                "debate": debate_result.to_dict() if debate_result else None,
                # 关联性分析结果
                "linkage": linkage,
                # 其他字段
                "resource_classification": resource_info.get("classification"),
                "strategy": strategy.to_dict(),
                "horizon": horizon.value if horizon else "unknown",
                "thinking_models": [
                    {
                        "name": m.name,
                        "version": m.version,
                        "status": m.status,
                        "confidence": getattr(m, "confidence", 0.5),
                    }
                    for m in thinking_models
                ],
                "conclusion": new_conclusion.to_dict(),
                "conflict_analysis": conflict_analysis,
            }

            logger.info(
                f"事件分析完成: horizon={result['horizon']}, "
                f"strategy={strategy.description}, "
                f"conflicts={conflict_analysis.get('conflict_count', 0) if conflict_analysis else 0}"
            )
            return result
        except Exception as e:
            logger.error(f"事件分析失败: {e}")
            raise AnalysisError(f"分析失败: {e}")

    def _analyze_stock_linkage(self, event_text: str, stock_code: str) -> dict[str, Any]:
        """分析事件与股票的关联性。

        Args:
            event_text: 事件文本。
            stock_code: 股票代码。

        Returns:
            关联性分析结果。
        """
        try:
            # 尝试获取股票名称和主营业务
            stock_name = ""
            stock_business = ""
            try:
                import akshare as ak
                df = ak.stock_individual_info_em(symbol=stock_code)
                if not df.empty:
                    info = dict(zip(df["item"], df["value"]))
                    stock_name = info.get("股票简称", "")
                    stock_business = info.get("主营业务", "")
            except Exception:
                pass

            return self.stock_linker.analyze_linkage(
                event_text=event_text,
                stock_code=stock_code,
                stock_name=stock_name,
                stock_business=stock_business,
            )
        except Exception as e:
            logger.error(f"关联性分析失败: {e}")
            return {
                "is_related": True,  # 默认继续分析
                "relevance_score": 0.5,
                "reasoning": f"关联性分析出错，默认继续: {e}",
                "analysis_type": "unknown",
                "relevant_stocks": [],
            }

    def _calibrate_confidence(
        self,
        raw_confidence: float,
        horizon: str,
        thinking_models: list[Any],
    ) -> float:
        """校准置信度。

        Args:
            raw_confidence: LLM 原始置信度。
            horizon: 时间周期。
            thinking_models: 使用的思维模式列表。

        Returns:
            校准后的置信度。
        """
        try:
            from core.cognitive_iterator import ConfidenceCalibrator

            calibrator = ConfidenceCalibrator()
            return calibrator.calibrate(
                raw_confidence=raw_confidence,
                horizon=horizon,
                thinking_models=[m.to_dict() for m in thinking_models],
            )
        except Exception as e:
            logger.debug(f"置信度校准跳过: {e}")
            return raw_confidence

    def _check_conflicts(self, new_conclusion: Conclusion) -> dict[str, Any] | None:
        """检测新结论与历史结论的冲突。

        Args:
            new_conclusion: 新产生的结论。

        Returns:
            冲突分析结果，无冲突或检测失败返回 None。
        """
        try:
            # 加载最近的历史结论（限制数量避免性能问题）
            historical = self.conflict_resolver.load_history(
                status="active",
                limit=50,
            )

            if not historical:
                return None

            # 执行批量冲突检测
            batch_result = self.conflict_resolver.batch_resolve(
                historical, new_conclusion
            )

            # 分析冲突结果
            conflict_results = batch_result.get("conflict_results", [])
            has_conflict = any(
                r.get("detection", {}).get("is_conflict", False)
                for r in conflict_results
            )

            # 提取冲突的详细信息和历史上下文
            active_conflicts = [
                r for r in conflict_results
                if r.get("detection", {}).get("is_conflict", False)
            ]

            historical_context = []
            for r in conflict_results:
                old_id = r.get("old_conclusion_id", "")
                # 查找对应的旧结论内容
                for old in historical:
                    if old.conclusion_id == old_id:
                        historical_context.append({
                            "conclusion_id": old_id,
                            "content": old.content,
                            "confidence": old.confidence,
                            "status": old.status,
                            "created_at": old.created_at,
                        })
                        break

            return {
                "has_conflict": has_conflict,
                "conflict_count": len(active_conflicts),
                "conflicts": [
                    {
                        "type": r.get("detection", {}).get("type", "unknown"),
                        "severity": r.get("detection", {}).get("severity", "low"),
                        "reason": r.get("detection", {}).get("reason", ""),
                        "action": r.get("action", ""),
                    }
                    for r in active_conflicts
                ],
                "historical_context": historical_context,
                "total_checked": len(historical),
            }
        except Exception as e:
            logger.warning(f"冲突检测失败: {e}")
            return None

    def _enrich_conclusion_with_conflicts(
        self,
        conclusion: Conclusion,
        conflict_analysis: dict[str, Any],
    ) -> Conclusion:
        """将冲突信息融入结论。

        当检测到冲突时，在结论的适用条件中添加边界条件，
        提醒使用者注意历史冲突背景。

        Args:
            conclusion: 原始结论。
            conflict_analysis: 冲突分析结果。

        Returns:
            增强后的结论。
        """
        if not conflict_analysis.get("has_conflict"):
            return conclusion

        # 添加冲突相关的边界条件
        conflict_conditions = []
        for conflict in conflict_analysis.get("conflicts", []):
            conflict_type = conflict.get("type", "unknown")
            reason = conflict.get("reason", "")
            if reason:
                conflict_conditions.append(
                    f"[冲突提示:{conflict_type}] {reason}"
                )

        # 添加历史上下文提醒
        historical = conflict_analysis.get("historical_context", [])
        if historical:
            conflict_conditions.append(
                f"历史相关结论数: {len(historical)}，"
                f"建议对比参考"
            )

        conclusion.applicable_conditions.extend(conflict_conditions)

        # 在结论内容中追加冲突标记
        conflict_note = (
            f"\n\n[CONFLICT_DETECTED] 本结论与 {len(historical)} 条"
            f"历史结论存在关联/冲突，请结合历史背景综合判断。"
        )
        conclusion.content += conflict_note

        return conclusion

    def _analyze_parallel(
        self,
        event_text: str,
        strategy: Any,
        resource_info: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """并行执行事件定性、影响推演和不确定性量化。

        事件定性和影响推演互不依赖，可以并行执行。
        不确定性量化依赖前两者的结果，在前两者完成后串行执行。

        Args:
            event_text: 事件文本。
            strategy: 动态分析策略。
            resource_info: 资源分类信息。

        Returns:
            (classification, impact, uncertainty) 三元组。
        """
        results = {}

        # 第一阶段：并行执行定性 + 影响推演
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_classify = executor.submit(
                self._classify_event, event_text, strategy, resource_info
            )
            future_impact = executor.submit(
                self._predict_impact, event_text, strategy
            )

            for future in as_completed({future_classify: "classification", future_impact: "impact"}):
                key = "classification" if future is future_classify else "impact"
                try:
                    results[key] = future.result(timeout=60)
                except Exception as e:
                    logger.error(f"并行分析任务 [{key}] 失败: {e}")
                    if key == "classification":
                        results[key] = {
                            "summary": "分析失败",
                            "sentiment": "中性",
                            "confidence": 0.0,
                        }
                    else:
                        results[key] = {
                            "short_term": "分析失败",
                            "medium_term": "分析失败",
                            "related_sectors": [],
                        }

        # 第二阶段：串行执行不确定性量化（依赖前两者的结果）
        try:
            results["uncertainty"] = self._assess_uncertainty(
                event_text,
                classification=results.get("classification"),
                logic=None,  # 逻辑拆解在 analyze() 中串行执行，此处尚未完成
                impact=results.get("impact"),
            )
        except Exception as e:
            logger.error(f"不确定性评估失败: {e}")
            results["uncertainty"] = {
                "assumptions": ["评估失败"],
                "risks": ["评估失败"],
            }

        return (
            results["classification"],
            results["impact"],
            results["uncertainty"],
        )

    def _retrieve_thinking_models(self, event_text: str) -> list[Any]:
        """检索相关的思维模式。

        新增：相似度阈值过滤（score < 0.6 丢弃）。

        Args:
            event_text: 事件文本。

        Returns:
            相关的思维模式列表。
        """
        SIMILARITY_THRESHOLD = 0.6

        try:
            results = self.thinking_store.vector_store.search(
                query=event_text,
                top_k=10,  # 扩大检索范围，再过滤
            )
            models = []
            for result in results:
                # 相似度阈值过滤
                score = result.get("score", 0.0)
                if score < SIMILARITY_THRESHOLD:
                    logger.debug(
                        f"思维模式过滤: score={score:.3f} < {SIMILARITY_THRESHOLD}"
                    )
                    continue

                try:
                    model = self.thinking_store._text_to_model(result["document"])
                    if model.is_active():
                        models.append(model)
                except Exception:
                    continue

            logger.info(f"检索到 {len(models)} 个相关思维模式（阈值={SIMILARITY_THRESHOLD}）")
            return models
        except Exception as e:
            logger.warning(f"思维模式检索失败: {e}")
            return []

    def _classify_event(
        self,
        event_text: str,
        strategy: Any | None = None,
        resource_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """事件定性分析。

        判断事件是利好/利空/中性，并给出置信度。
        增强：结合动态策略和资源分类信息。

        Args:
            event_text: 事件文本。
            strategy: 动态分析策略。
            resource_info: 资源分类信息。

        Returns:
            包含 summary、sentiment、confidence 的字典。
        """
        strategy_desc = ""
        if strategy:
            strategy_desc = (
                f"\n当前分析策略: {strategy.description}\n"
                f"宏观权重: {strategy.macro_weight * 100:.0f}%, "
                f"技术权重: {strategy.technical_weight * 100:.0f}%\n"
            )

        resource_desc = ""
        if resource_info:
            classification = resource_info.get("classification", {})
            resource_desc = (
                f"\n资源分类: {classification.get('category', 'unknown')}/"
                f"{classification.get('subcategory', 'unknown')}\n"
            )

        system_prompt = f"""你是一位专业的 A 股金融分析师。请对给定的新闻/公告进行事件定性分析。
{strategy_desc}{resource_desc}
要求：
1. 用一句话概括事件核心性质
2. 判断是利好、利空还是中性
3. 给出置信度评分（0-100%）
4. 如果输入中包含【实时行情数据】，请在概括中提及当前股价和涨跌幅
5. 只输出 JSON 格式，不要其他解释

输出格式：
{{
  "summary": "一句话概括",
  "sentiment": "利好|利空|中性",
  "confidence": 0.85
}}"""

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

    def _analyze_logic(
        self,
        event_text: str,
        strategy: Any | None = None,
        thinking_models: list[Any] | None = None,
        use_rag: bool = True,
    ) -> dict[str, str]:
        """逻辑拆解分析。

        从直接影响、间接传导、资金面三个维度拆解。
        增强：结合动态策略和思维模式。

        Args:
            event_text: 事件文本。
            strategy: 动态分析策略。
            thinking_models: 相关思维模式列表。
            use_rag: 是否启用 RAG 检索增强。

        Returns:
            包含 direct、indirect、capital 的字典。
        """
        # 构建思维模式上下文（含冲突历史注入）
        thinking_context = ""
        if thinking_models:
            thinking_context = "\n相关思维模式：\n"
            for model in thinking_models:
                thinking_context += (
                    f"- {model.name}: {model.definition[:100]}...\n"
                )

        # 注入冲突上下文
        try:
            from core.cognitive_iterator import ConflictContextInjector

            injector = ConflictContextInjector(
                conflict_resolver=self.conflict_resolver
            )
            thinking_context = injector.inject(
                event_text=event_text,
                thinking_context=thinking_context,
            )
        except Exception as e:
            logger.debug(f"冲突上下文注入跳过: {e}")

        strategy_context = ""
        if strategy:
            strategy_context = (
                f"\n分析策略: {strategy.description}\n"
                f"宏观权重 {strategy.macro_weight * 100:.0f}%, "
                f"技术权重 {strategy.technical_weight * 100:.0f}%\n"
            )

        # 使用 RAG 检索增强
        base_prompt = f"""你是一位专业的 A 股金融分析师。请基于以下背景知识，对给定事件进行逻辑拆解。
{strategy_context}{thinking_context}
背景知识：
{{context}}

事件：
{{query}}

请从以下三个维度分析：
1. 直接影响：对涉事公司/行业的直接冲击
2. 间接传导：对上下游产业链的影响
3. 资金面/情绪面：对板块热度、资金流向的预判

只输出 JSON 格式：
{{
  "direct": "直接影响分析",
  "indirect": "间接传导分析",
  "capital": "资金面/情绪面分析"
}}"""

        try:
            if use_rag:
                augmented_prompt = self.rag.augment_prompt(event_text, base_prompt)
            else:
                # RAG 禁用时，直接使用原始 prompt（无检索上下文）
                augmented_prompt = base_prompt.format(
                    query=event_text, context="暂无相关背景知识（RAG 已禁用）。"
                )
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

    def _predict_impact(
        self,
        event_text: str,
        strategy: Any | None = None,
    ) -> dict[str, str]:
        """影响推演分析。

        预测短期（1-3天）和中期（1-3月）影响。
        增强：结合动态策略调整分析重点。

        Args:
            event_text: 事件文本。
            strategy: 动态分析策略。

        Returns:
            包含 short_term、medium_term 的字典。
        """
        strategy_context = ""
        if strategy:
            if strategy.horizon.value == "short":
                strategy_context = (
                    "\n【短期分析重点】重点关注技术面的板块异动、"
                    "资金流向、量价关系。宏观因素仅作辅助。\n"
                )
            elif strategy.horizon.value == "long":
                strategy_context = (
                    "\n【长期分析重点】重点关注宏观逻辑、产业趋势、"
                    "政策导向。技术分析仅作入场时机参考。\n"
                )
            else:
                strategy_context = (
                    "\n【中期分析重点】宏观与技术并重，"
                    "关注行业轮动和板块效应。\n"
                )

        system_prompt = f"""你是一位专业的 A 股金融分析师。请对给定事件进行影响推演。
{strategy_context}
要求：
1. 短期（1-3天）：大概率引发的板块异动方向
2. 中期（1-3月）：若逻辑兑现的中期影响
3. 识别关联板块
4. 如果用户询问"明天买入收益如何"，请基于当前技术面给出客观分析，明确说明无法预测未来收益，只能分析当前技术形态
5. 只输出 JSON 格式

输出格式：
{{
  "short_term": "短期影响分析",
  "medium_term": "中期影响分析",
  "related_sectors": ["板块1", "板块2"]
}}"""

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

    def _assess_uncertainty(
        self,
        event_text: str,
        classification: dict[str, Any] | None = None,
        logic: dict[str, str] | None = None,
        impact: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """不确定性量化。

        列出前提假设和潜在风险。

        Args:
            event_text: 事件文本。
            classification: 事件定性结果（summary, sentiment, confidence）。
            logic: 逻辑拆解结果（direct, indirect, capital）。
            impact: 影响推演结果（short_term, medium_term, related_sectors）。

        Returns:
            包含 assumptions、risks 的字典。
        """
        system_prompt = """你是一位专业的 A 股金融分析师。请基于已完成的分析结果，列出不确定性。

要求：
1. 前提假设：列出上述分析所依赖的假设条件（至少 2 条）
2. 关注风险：列出黑天鹅风险或需要持续跟踪的变量（至少 2 条）
3. 只输出 JSON 格式，不要其他解释

输出格式：
{
  "assumptions": ["假设1", "假设2"],
  "risks": ["风险1", "风险2"]
}"""

        # 构建包含前面分析结果的上下文
        context_parts = [f"【事件】\n{event_text}\n"]

        if classification:
            context_parts.append(
                f"【事件定性】\n"
                f"结论：{classification.get('summary', '未提供')}\n"
                f"判断：{classification.get('sentiment', '中性')}"
                f"（置信度 {classification.get('confidence', 0):.0%}）\n"
            )

        if logic:
            context_parts.append(
                f"【逻辑拆解】\n"
                f"1. 直接影响：{logic.get('direct', '未提供')}\n"
                f"2. 间接传导：{logic.get('indirect', '未提供')}\n"
                f"3. 资金面/情绪面：{logic.get('capital', '未提供')}\n"
            )

        if impact:
            sectors = impact.get('related_sectors', [])
            sectors_str = f"关联板块：{', '.join(sectors)}" if sectors else ""
            context_parts.append(
                f"【影响推演】\n"
                f"- 短期：{impact.get('short_term', '未提供')}\n"
                f"- 中期：{impact.get('medium_term', '未提供')}\n"
                f"{sectors_str}\n"
            )

        context_parts.append(
            "请基于以上已完成的全部分析，评估其不确定性："
            "列出分析依赖的前提假设和需要关注的风险。"
        )
        prompt = "\n".join(context_parts)

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            parsed = self._parse_json_response(response)
            assumptions = parsed.get("assumptions", [])
            risks = parsed.get("risks", [])
            # 兜底：如果 LLM 返回空数组，提供默认提示
            if not assumptions:
                assumptions = ["信息不足，无法列出具体假设"]
            if not risks:
                risks = ["信息不足，无法列出具体风险"]
            return {
                "assumptions": assumptions,
                "risks": risks,
            }
        except Exception as e:
            logger.error(f"不确定性评估失败: {e}")
            return {
                "assumptions": ["评估失败"],
                "risks": ["评估失败"],
            }

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        """解析 LLM 返回的 JSON 响应。

        支持处理中文引号、多余换行等常见格式问题。

        Args:
            response: LLM 原始响应文本。

        Returns:
            解析后的字典。
        """
        # 预处理：替换中文引号为英文引号，修复常见 JSON 格式问题
        def _normalize_json(text: str) -> str:
            # 中文引号 -> 英文引号
            text = text.replace("\u201c", '"').replace("\u201d", '"')
            # 中文单引号 -> 英文单引号
            text = text.replace("\u2018", "'").replace("\u2019", "'")
            # 去除尾部逗号（JSON 不允许）
            text = re.sub(r",(\s*[}\]])", r"\1", text)
            return text

        # 尝试直接解析（含预处理）
        normalized = _normalize_json(response)
        try:
            return json.loads(normalized)
        except json.JSONDecodeError:
            pass

        # 尝试提取 JSON 代码块
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            normalized = _normalize_json(json_match.group(1))
            try:
                return json.loads(normalized)
            except json.JSONDecodeError:
                pass

        # 尝试提取任意 JSON 对象
        json_match = re.search(r"(\{.*\})", response, re.DOTALL)
        if json_match:
            normalized = _normalize_json(json_match.group(1))
            try:
                return json.loads(normalized)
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
        realtime = result.get("realtime_data", {})
        linkage = result.get("linkage")
        stock_code = result.get("stock_code", "")

        lines = []

        # === 关联性判断 ===
        if linkage and stock_code:
            is_related = linkage.get("is_related", False)
            score = linkage.get("relevance_score", 0)
            reasoning = linkage.get("reasoning", "")
            analysis_type = linkage.get("analysis_type", "unknown")

            lines.append("【事件-股票关联性判断】")
            if is_related:
                lines.append(f"✅ 该事件与股票 {stock_code} 存在关联（关联度: {score:.0%}）")
                lines.append(f"   关联类型: {analysis_type}")
            else:
                lines.append(f"⚠️  该事件与股票 {stock_code} 关联度较低（{score:.0%}）")
                lines.append(f"   原因: {reasoning}")

                # 推荐相关股票
                relevant = linkage.get("relevant_stocks", [])
                if relevant:
                    lines.append("   推荐关注的相关股票:")
                    for s in relevant[:5]:
                        lines.append(
                            f"   • {s.get('code', '')} {s.get('name', '')} - {s.get('reason', '')}"
                        )
            lines.append("")

        # === 事件时间 ===
        event_time = result.get("event_time", {})
        if event_time:
            lines.append("【事件时间】")
            if event_time.get("event_date_str"):
                lines.append(f"提取日期: {event_time['event_date_str']}")
                lines.append(f"置信度: {event_time.get('confidence', 0):.0%}")
                lines.append(f"来源: {event_time.get('source', '')}")
            else:
                lines.append("⚠️ 未能从文本中提取事件日期，分析基于当前数据")
            lines.append("")

        # === 实时数据摘要 ===
        quote = realtime.get("quote")
        trend = realtime.get("recent_trend")
        if quote or trend:
            lines.append("【实时数据摘要】")
            if quote:
                lines.append(
                    f"当前股价: {quote['close']:.2f} 元 "
                    f"({quote['change_pct']:+.2f}%)"
                )
            if trend:
                trend_parts = []
                if 'change_5d_pct' in trend:
                    trend_parts.append(f"5日{trend['change_5d_pct']:+.2f}%")
                if 'change_20d_pct' in trend:
                    trend_parts.append(f"20日{trend['change_20d_pct']:+.2f}%")
                trend_str = " / ".join(trend_parts)
                ma_parts = []
                if 'ma5' in trend:
                    ma_parts.append(f"5日线{trend['ma5']:.2f}")
                if 'ma10' in trend:
                    ma_parts.append(f"10日线{trend['ma10']:.2f}")
                if 'ma20' in trend:
                    ma_parts.append(f"20日线{trend['ma20']:.2f}")
                ma_str = " / ".join(ma_parts)
                lines.append(f"技术走势: {trend_str} | {ma_str}")
            lines.append("")

        # === 事件定性 ===
        lines.extend([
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
        ])

        related = impact.get("related_sectors", [])
        if related:
            lines.append(f"- 关联板块：{', '.join(related)}")

        # === 短线技术指标分析 ===
        technical = result.get("technical_analysis")
        if technical and "error" not in technical:
            lines.extend(["", "【短线技术指标分析】"])
            price = technical.get("price", {})
            if price:
                lines.append(
                    f"最新价: {price.get('latest', '-')} 元 "
                    f"({price.get('change_pct', 0):+.2f}%)"
                )
            
            ma = technical.get("moving_averages", {})
            if ma:
                lines.append(f"均线排列: {ma.get('arrangement', '-')}")
                lines.append(
                    f"MA5: {ma.get('ma5', '-')} | MA10: {ma.get('ma10', '-')} | "
                    f"MA20: {ma.get('ma20', '-')}"
                )
            
            vol = technical.get("volume", {})
            if vol and "error" not in vol:
                lines.append(f"量价关系: {vol.get('price_volume_relation', '-')}")
                lines.append(f"量能比(5日/20日): {vol.get('ratio_20', '-')}")
            
            momentum = technical.get("momentum", {})
            if momentum:
                rsi = momentum.get("rsi6")
                if rsi is not None:
                    lines.append(f"RSI(6): {rsi} ({momentum.get('rsi_signal', '')})")
                macd = momentum.get("macd_signal", "")
                if macd:
                    lines.append(f"MACD: {macd}")
            
            volatility = technical.get("volatility", {})
            if volatility and "error" not in volatility:
                lines.append(f"布林带位置: {volatility.get('boll_position', '-')}")
            
            sr = technical.get("support_resistance", {})
            if sr and "error" not in sr:
                lines.append(
                    f"支撑位: {sr.get('nearest_support', '-')} "
                    f"(距离 {sr.get('dist_to_support_pct', 0):.1f}%) | "
                    f"阻力位: {sr.get('nearest_resistance', '-')} "
                    f"(距离 {sr.get('dist_to_resistance_pct', 0):.1f}%)"
                )
            
            lines.append(
                f"综合技术评级: {technical.get('overall_rating', '-')} "
                f"(评分: {technical.get('overall_score', 0):.1f})"
            )

        # === 行业影响评估 ===
        industry = result.get("industry_impact")
        if industry:
            lines.extend(["", "【行业影响评估】"])
            lines.append(f"所属行业: {industry.get('industry', '-')}")
            lines.append(f"影响方向: {industry.get('impact_direction', '-')}")
            lines.append(f"影响程度: {industry.get('impact_magnitude', '-')}")
            lines.append(f"影响力评级: {industry.get('influence_level', '-')}")
            lines.append(f"影响分数: {industry.get('impact_score', 0):.1f}/100")
            
            segments = industry.get("affected_segments", [])
            if segments:
                lines.append(f"受影响环节: {', '.join(segments)}")
            
            chain = industry.get("chain_reaction", "")
            if chain:
                lines.append(f"产业链传导: {chain}")
            
            lines.append(f"影响时间维度: {industry.get('time_horizon', '-')}")
            lines.append(f"评估置信度: {industry.get('confidence', 0):.0%}")

        # === 操作建议（基于实时数据） ===
        if quote and linkage and linkage.get("is_related"):
            lines.extend(self._format_trading_advice(quote, trend, sentiment))

        # === 不确定性说明 ===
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

    def _format_trading_advice(
        self,
        quote: dict[str, Any],
        trend: dict[str, Any] | None,
        sentiment: str,
    ) -> list[str]:
        """格式化操作建议。

        Args:
            quote: 行情数据。
            trend: 走势数据。
            sentiment: 情绪判断。

        Returns:
            格式化后的文本行列表。
        """
        lines = ["", "【操作建议】"]

        # 基于技术面的简单建议
        advice_parts = []

        if trend:
            close = quote.get("close", 0)
            ma5 = trend.get("ma5", 0)
            ma10 = trend.get("ma10", 0)
            ma20 = trend.get("ma20", 0)
            change_5d = trend.get("change_5d_pct", 0)
            vol_ratio = trend.get("volume_ratio", 1.0)

            # 趋势判断
            if close > ma5 > ma10 > ma20:
                advice_parts.append("技术形态：多头排列，趋势向上")
            elif close < ma5 < ma10 < ma20:
                advice_parts.append("技术形态：空头排列，趋势向下")
            elif close > ma20:
                advice_parts.append("技术形态：股价在20日均线上方，中期趋势尚可")
            else:
                advice_parts.append("技术形态：股价在20日均线下方，中期偏弱")

            # 量能判断
            if vol_ratio > 1.5:
                advice_parts.append(f"量能状态：放量（量比{vol_ratio:.1f}），资金关注度提升")
            elif vol_ratio < 0.8:
                advice_parts.append(f"量能状态：缩量（量比{vol_ratio:.1f}），交投清淡")

            # 结合事件情绪的简单建议
            if sentiment in ("利好", "强烈利好"):
                if close > ma5:
                    advice_parts.append("事件驱动：利好+股价站上短期均线，可关注回调低吸机会")
                else:
                    advice_parts.append("事件驱动：利好但股价偏弱，需观察资金是否认可")
            elif sentiment in ("利空", "强烈利空"):
                if close < ma5:
                    advice_parts.append("事件驱动：利空+股价走弱，注意风险控制")
                else:
                    advice_parts.append("事件驱动：利空但股价偏强，或已部分消化")

        for part in advice_parts:
            lines.append(f"• {part}")

        lines.append("⚠️ 以上建议仅为技术面+事件面简单结合，不构成投资建议")
        return lines
