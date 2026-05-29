"""资源分类与语义筛选模块。

自动对导入的文字/视频资料进行分类（宏观/技术/另类数据），
提取因果链、模式、情绪指标等特征，并标注元数据。
"""

import json
import re
from typing import Any

from config import settings
from core.llm_provider import BaseLLM, LLMFactory
from utils.logger import get_logger

logger = get_logger()


class ClassificationError(Exception):
    """分类异常。"""

    pass


class ResourceClassifier:
    """资源分类器。

    基于关键词匹配 + LLM 判断，对金融资料进行自动分类和特征提取。
    """

    # 一级分类关键词映射
    CATEGORY_KEYWORDS = {
        "macro": {
            "keywords": [
                "利率", "通胀", "GDP", "财政", "货币", "央行", "美联储",
                "降准", "降息", "加息", "流动性", "M2", "CPI", "PPI",
                "地缘政治", "地缘", "贸易战", "关税", "汇率", "人民币",
                "经济周期", "库存周期", "美林时钟", "康波周期",
                "财政政策", "货币政策", "宽松", "紧缩", "量化宽松",
            ],
            "subcategories": {
                "policy": ["政策", "财政", "货币", "央行", "降准", "降息", "加息"],
                "liquidity": ["流动性", "M2", "宽松", "紧缩", "资金", "利率"],
                "geopolitics": ["地缘", "政治", "战争", "冲突", "贸易", "关税"],
                "cycle": ["周期", "库存", "美林时钟", "康波", "经济周期"],
            },
        },
        "technical": {
            "keywords": [
                "K线", "成交量", "均线", "MACD", "KDJ", "RSI", "布林带",
                "波浪", "缠论", "道氏", "趋势线", "支撑", "阻力", "突破",
                "形态", "头肩顶", "双底", "三角形", "旗形", "楔形",
                "量价", "放量", "缩量", "背离", "金叉", "死叉",
                "分时", "日线", "周线", "月线", "筹码", "换手率",
            ],
            "subcategories": {
                "price_volume": ["量价", "成交量", "放量", "缩量", "换手"],
                "pattern": ["形态", "K线", "头肩", "双底", "三角形", "突破"],
                "indicator": ["均线", "MACD", "KDJ", "RSI", "布林带", "金叉", "死叉"],
                "theory": ["波浪", "缠论", "道氏", "趋势线"],
            },
        },
        "alternative": {
            "keywords": [
                "舆情", "情绪", "恐慌", "贪婪", "散户", "机构", "北向",
                "调研", "纪要", "电话会议", "专家", "产业链", "供应链",
                "高频", "卫星", "信用卡", "航运", "集装箱", "用电",
                "搜索指数", "百度", "微信", "热度", "关注度",
                "龙虎榜", "大宗交易", "融资融券", "质押", "减持",
            ],
            "subcategories": {
                "sentiment": ["舆情", "情绪", "恐慌", "贪婪", "散户", "机构"],
                "research": ["调研", "纪要", "电话会议", "专家", "路演"],
                "supply_chain": ["产业链", "供应链", "上下游", "库存", "产能"],
                "alternative_data": ["高频", "卫星", "信用卡", "用电", "搜索"],
            },
        },
    }

    def __init__(self, llm: BaseLLM | None = None) -> None:
        """初始化分类器。

        Args:
            llm: LLM 实例，为 None 时自动创建。
        """
        self.llm = llm or LLMFactory.create()

    def classify_by_keywords(self, text: str) -> dict[str, Any]:
        """基于关键词进行快速分类。

        Args:
            text: 资料文本。

        Returns:
            分类结果字典，包含 category、subcategory、match_scores。
        """
        scores = {}
        for category, config in self.CATEGORY_KEYWORDS.items():
            score = 0
            matched_keywords = []
            for keyword in config["keywords"]:
                count = text.count(keyword)
                if count > 0:
                    score += count
                    matched_keywords.append(keyword)
            scores[category] = {
                "score": score,
                "matched_keywords": matched_keywords,
            }

        # 确定主分类
        primary_category = max(scores, key=lambda x: scores[x]["score"])
        primary_score = scores[primary_category]["score"]

        # 如果所有分类分数都为 0，标记为 unknown
        if primary_score == 0:
            return {
                "category": "unknown",
                "subcategory": "unknown",
                "match_scores": scores,
                "confidence": 0.0,
            }

        # 确定二级分类
        subcategory_scores = {}
        for subcat, keywords in self.CATEGORY_KEYWORDS[primary_category][
            "subcategories"
        ].items():
            sub_score = sum(text.count(kw) for kw in keywords)
            subcategory_scores[subcat] = sub_score

        primary_subcategory = max(subcategory_scores, key=lambda x: subcategory_scores[x])

        # 计算置信度（主分类分数 / 总分数）
        total_score = sum(s["score"] for s in scores.values())
        confidence = primary_score / total_score if total_score > 0 else 0.0

        return {
            "category": primary_category,
            "subcategory": primary_subcategory,
            "match_scores": scores,
            "confidence": round(confidence, 2),
        }

    def classify_by_llm(self, text: str) -> dict[str, Any]:
        """基于 LLM 进行深度分类。

        Args:
            text: 资料文本。

        Returns:
            分类结果字典，包含 category、subcategory、dimensions、reasoning。
        """
        system_prompt = """你是一位专业的金融资料分类专家。请对以下资料进行分类分析。

分类体系：
- macro（宏观逻辑）：政策、流动性、经济周期、地缘政治等
- technical（技术分析）：K线、量价、形态、指标、波浪缠论等
- alternative（另类数据）：舆情情绪、调研纪要、产业链、高频数据等

请输出 JSON 格式：
{
  "category": "macro|technical|alternative",
  "subcategory": "具体子类",
  "dimensions": ["分析维度1", "分析维度2"],
  "reasoning": "分类理由",
  "confidence": 0.85
}"""

        # 截断文本避免过长
        truncated = text[:3000] if len(text) > 3000 else text
        prompt = f"请分类以下金融资料：\n\n{truncated}"

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            parsed = self._parse_json_response(response)
            return {
                "category": parsed.get("category", "unknown"),
                "subcategory": parsed.get("subcategory", "unknown"),
                "dimensions": parsed.get("dimensions", []),
                "reasoning": parsed.get("reasoning", ""),
                "confidence": parsed.get("confidence", 0.5),
                "method": "llm",
            }
        except Exception as e:
            logger.error(f"LLM 分类失败: {e}")
            return {
                "category": "unknown",
                "subcategory": "unknown",
                "dimensions": [],
                "reasoning": f"分类失败: {e}",
                "confidence": 0.0,
                "method": "llm",
            }

    def classify(self, text: str, use_llm: bool = True) -> dict[str, Any]:
        """综合分类：先关键词快速分类，再用 LLM 确认。

        Args:
            text: 资料文本。
            use_llm: 是否使用 LLM 进行深度分类。

        Returns:
            综合分类结果。
        """
        keyword_result = self.classify_by_keywords(text)

        # 如果关键词置信度高，直接返回
        if keyword_result["confidence"] >= 0.8:
            logger.info(
                f"关键词分类完成: {keyword_result['category']}/"
                f"{keyword_result['subcategory']}"
            )
            return {**keyword_result, "method": "keyword"}

        # 关键词置信度低，使用 LLM 补充
        if use_llm:
            llm_result = self.classify_by_llm(text)
            # 如果 LLM 置信度更高，采用 LLM 结果
            if llm_result["confidence"] > keyword_result["confidence"]:
                logger.info(
                    f"LLM 分类完成: {llm_result['category']}/"
                    f"{llm_result['subcategory']}"
                )
                return llm_result

        logger.info(
            f"关键词分类完成: {keyword_result['category']}/"
            f"{keyword_result['subcategory']}"
        )
        return keyword_result

    def extract_features(self, text: str, category: str) -> dict[str, Any]:
        """根据分类提取特征。

        Args:
            text: 资料文本。
            category: 分类结果。

        Returns:
            特征字典。
        """
        features = {
            "causal_chains": [],
            "patterns": [],
            "sentiment_indicators": [],
            "marginal_changes": [],
        }

        if category == "macro":
            features["causal_chains"] = self._extract_causal_chains(text)
        elif category == "technical":
            features["patterns"] = self._extract_patterns(text)
        elif category == "alternative":
            features["sentiment_indicators"] = self._extract_sentiment(text)
            features["marginal_changes"] = self._extract_marginal_changes(text)

        return features

    def _extract_causal_chains(self, text: str) -> list[dict[str, str]]:
        """提取因果链（宏观资料）。

        识别模式："A -> B -> C" 或 "因为 A，所以 B，导致 C"。
        """
        chains = []
        # 简单规则提取
        cause_effect_patterns = [
            r"(.+?)[导致|引发|造成|引起|使得](.+?)[，。；]",
            r"(.+?)[因此|所以|从而|进而](.+?)[，。；]",
        ]
        for pattern in cause_effect_patterns:
            matches = re.findall(pattern, text)
            for cause, effect in matches:
                chains.append({"cause": cause.strip(), "effect": effect.strip()})
        return chains

    def _extract_patterns(self, text: str) -> list[dict[str, Any]]:
        """提取模式（技术资料）。

        识别图形定义和触发条件。
        """
        patterns = []
        # 识别技术形态
        pattern_keywords = [
            "头肩顶", "头肩底", "双顶", "双底", "三角形", "旗形",
            "楔形", "矩形", "圆弧顶", "圆弧底", "V形", "W形",
        ]
        for keyword in pattern_keywords:
            if keyword in text:
                # 提取 surrounding context
                idx = text.index(keyword)
                start = max(0, idx - 50)
                end = min(len(text), idx + 50)
                context = text[start:end]
                patterns.append({
                    "name": keyword,
                    "context": context,
                    "trigger": "",  # 可由 LLM 进一步提取
                })
        return patterns

    def _extract_sentiment(self, text: str) -> list[dict[str, Any]]:
        """提取情绪指标（另类数据）。"""
        indicators = []
        sentiment_keywords = {
            "恐慌": "fear",
            "贪婪": "greed",
            "乐观": "optimistic",
            "悲观": "pessimistic",
            "谨慎": "cautious",
            "激进": "aggressive",
        }
        for keyword, sentiment in sentiment_keywords.items():
            if keyword in text:
                indicators.append({"keyword": keyword, "sentiment": sentiment})
        return indicators

    def _extract_marginal_changes(self, text: str) -> list[dict[str, str]]:
        """提取边际变化（另类数据）。"""
        changes = []
        change_patterns = [
            r"(.+?)[环比|同比][上升|下降|增长|减少|改善|恶化](.+?)[，。；]",
        ]
        for pattern in change_patterns:
            matches = re.findall(pattern, text)
            for metric, direction in matches:
                changes.append({"metric": metric.strip(), "direction": direction.strip()})
        return changes

    def process_resource(
        self,
        text: str,
        source: str = "",
        resource_type: str = "text",
    ) -> dict[str, Any]:
        """处理完整资源：分类 + 特征提取 + 元数据生成。

        Args:
            text: 资料文本。
            source: 来源标识。
            resource_type: 资源类型（text/video/audio）。

        Returns:
            完整的处理结果，可直接用于索引。
        """
        logger.info(f"开始处理资源: {source[:50] if source else 'unknown'}...")

        # 1. 分类
        classification = self.classify(text)

        # 2. 特征提取
        features = self.extract_features(text, classification.get("category", "unknown"))

        # 3. 构建元数据
        metadata = {
            "source": source,
            "resource_type": resource_type,
            "category": classification.get("category", "unknown"),
            "subcategory": classification.get("subcategory", "unknown"),
            "classification_confidence": classification.get("confidence", 0.0),
            "classification_method": classification.get("method", "unknown"),
            "dimensions": classification.get("dimensions", []),
            "features": features,
        }

        logger.info(
            f"资源处理完成: category={metadata['category']}, "
            f"subcategory={metadata['subcategory']}"
        )

        return {
            "text": text,
            "metadata": metadata,
            "classification": classification,
            "features": features,
        }

    @staticmethod
    def _parse_json_response(response: str) -> dict[str, Any]:
        """解析 LLM 返回的 JSON。"""
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        json_match = re.search(r"(\{.*\})", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        return {"raw_response": response}
