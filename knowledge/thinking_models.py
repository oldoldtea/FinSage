"""思维模式提取与长期记忆库。

从分析文本中提取可复用的思维框架（如美林时钟、库存周期等），
进行版本化管理，支持冲突检测与历史追溯。
"""

import json
import time
from typing import Any

from config import settings
from knowledge.vector_store import VectorStore
from utils.logger import get_logger

logger = get_logger()


class ThinkingModelError(Exception):
    """思维模式异常。"""

    pass


class ThinkingModel:
    """思维模式实体。

    代表一个可复用的分析框架，包含名称、定义、适用条件、
    历史验证记录和版本信息。
    """

    def __init__(
        self,
        name: str,
        definition: str,
        applicable_conditions: list[str],
        historical_cases: list[dict[str, Any]],
        version: int = 1,
        status: str = "active",
        source: str = "",
        created_at: float | None = None,
        confidence: float = 0.5,
    ) -> None:
        """初始化思维模式。

        Args:
            name: 模式名称（如"美林时钟"）。
            definition: 模式定义描述。
            applicable_conditions: 适用条件列表。
            historical_cases: 历史验证案例。
            version: 版本号。
            status: 状态（active/deprecated/suspended）。
            source: 来源资料。
            created_at: 创建时间戳。
            confidence: 验证置信度 (0-1)，由认知迭代引擎更新。
        """
        self.name = name
        self.definition = definition
        self.applicable_conditions = applicable_conditions
        self.historical_cases = historical_cases
        self.version = version
        self.status = status
        self.source = source
        self.created_at = created_at or time.time()
        self.confidence = confidence

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "name": self.name,
            "definition": self.definition,
            "applicable_conditions": self.applicable_conditions,
            "historical_cases": self.historical_cases,
            "version": self.version,
            "status": self.status,
            "source": self.source,
            "created_at": self.created_at,
            "confidence": getattr(self, "confidence", 0.5),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingModel":
        """从字典反序列化。"""
        return cls(
            name=data["name"],
            definition=data["definition"],
            applicable_conditions=data.get("applicable_conditions", []),
            historical_cases=data.get("historical_cases", []),
            version=data.get("version", 1),
            status=data.get("status", "active"),
            source=data.get("source", ""),
            created_at=data.get("created_at"),
            confidence=data.get("confidence", 0.5),
        )

    def is_active(self) -> bool:
        """检查是否处于激活状态。"""
        return self.status == "active"


class ThinkingModelStore:
    """思维模式存储。

    基于 ChromaDB 实现长期记忆库，支持版本管理和冲突检测。
    """

    COLLECTION_NAME = "thinking_models"

    def __init__(self, vector_store: VectorStore | None = None) -> None:
        """初始化存储。

        Args:
            vector_store: 向量存储实例，为 None 时自动创建。
        """
        self.vector_store = vector_store or VectorStore(
            collection_name=self.COLLECTION_NAME
        )

    def save(self, model: ThinkingModel) -> str:
        """保存思维模式。

        保存前将旧版本标记为 deprecated，避免检索时新旧版本共存。

        Args:
            model: 思维模式实例。

        Returns:
            文档 ID。
        """
        doc_id = f"{model.name}_v{model.version}"

        # 如果版本 > 1，将旧版本标记为 deprecated
        if model.version > 1:
            try:
                old_version = model.version - 1
                old_doc_id = f"{model.name}_v{old_version}"
                self.vector_store.update(
                    ids=[old_doc_id],
                    documents=[""],
                    metadatas=[{
                        "source": model.source,
                        "model_name": model.name,
                        "version": old_version,
                        "status": "deprecated",
                        "created_at": model.created_at,
                    }],
                )
                logger.debug(f"思维模式旧版本已标记废弃: {model.name} v{old_version}")
            except Exception as e:
                logger.warning(f"标记旧版本失败: {e}")

        text = self._model_to_text(model)
        metadata = {
            "source": model.source,
            "model_name": model.name,
            "version": model.version,
            "status": model.status,
            "created_at": model.created_at,
        }

        self.vector_store.add_documents([text], [metadata], ids=[doc_id])
        logger.info(f"思维模式已保存: {model.name} v{model.version}")
        return doc_id

    def find_by_name(self, name: str) -> list[ThinkingModel]:
        """按名称查找思维模式。

        Args:
            name: 模式名称。

        Returns:
            匹配的思维模式列表（按版本降序）。
        """
        results = self.vector_store.search(
            query=name,
            top_k=20,
            filter_dict={"model_name": name},
        )

        models = []
        for result in results:
            try:
                model = self._text_to_model(result["document"])
                models.append(model)
            except Exception as e:
                logger.warning(f"解析思维模式失败: {e}")
                continue

        # 按版本降序排列
        models.sort(key=lambda m: m.version, reverse=True)
        return models

    def find_active(self, name: str) -> ThinkingModel | None:
        """查找激活状态的思维模式。

        Args:
            name: 模式名称。

        Returns:
            最新激活的思维模式，不存在则返回 None。
        """
        models = self.find_by_name(name)
        for model in models:
            if model.is_active():
                return model
        return None

    def deprecate(self, name: str, version: int, reason: str = "") -> bool:
        """标记思维模式为废弃。

        永不物理删除，仅修改状态。原地更新版本状态。

        Args:
            name: 模式名称。
            version: 版本号。
            reason: 废弃原因。

        Returns:
            是否成功。
        """
        models = self.find_by_name(name)
        for model in models:
            if model.version == version:
                model.status = "deprecated"
                if reason:
                    model.definition += f"\n\n[DEPRECATED] {reason}"
                # 使用 update 原地修改
                doc_id = f"{model.name}_v{model.version}"
                text = self._model_to_text(model)
                metadata = {
                    "source": model.source,
                    "model_name": model.name,
                    "version": model.version,
                    "status": model.status,
                    "created_at": model.created_at,
                }
                self.vector_store.update(
                    ids=[doc_id],
                    documents=[text],
                    metadatas=[metadata],
                )
                logger.info(f"思维模式已废弃: {name} v{version} - {reason}")
                return True
        return False

    def list_all(self, status: str | None = None) -> list[ThinkingModel]:
        """列出所有思维模式。

        Args:
            status: 状态过滤（active/deprecated/suspended）。

        Returns:
            思维模式列表。
        """
        results = self.vector_store.search(
            query="思维模式",
            top_k=100,
        )

        models = []
        for result in results:
            try:
                model = self._text_to_model(result["document"])
                if status is None or model.status == status:
                    models.append(model)
            except Exception as e:
                logger.warning(f"解析思维模式失败: {e}")
                continue

        return models

    def get_next_version(self, name: str) -> int:
        """获取下一个版本号。

        Args:
            name: 模式名称。

        Returns:
            下一个版本号。
        """
        models = self.find_by_name(name)
        if not models:
            return 1
        return models[0].version + 1

    def _model_to_text(self, model: ThinkingModel) -> str:
        """将思维模式转为文本（用于向量化）。"""
        # 优先使用 JSON 格式保存完整数据（包括 historical_cases 和 confidence）
        try:
            return json.dumps(model.to_dict(), ensure_ascii=False)
        except Exception:
            # 降级为结构化文本
            pass
        return (
            f"思维模式: {model.name}\n"
            f"定义: {model.definition}\n"
            f"适用条件: {', '.join(model.applicable_conditions)}\n"
            f"历史案例数: {len(model.historical_cases)}\n"
            f"版本: {model.version}\n"
            f"状态: {model.status}\n"
            f"置信度: {getattr(model, 'confidence', 0.5)}"
        )

    def _text_to_model(self, text: str) -> ThinkingModel:
        """从文本解析思维模式。"""
        # 尝试从 JSON 解析
        try:
            data = json.loads(text)
            return ThinkingModel.from_dict(data)
        except (json.JSONDecodeError, KeyError):
            pass

        # 从结构化文本解析
        lines = text.split("\n")
        name = ""
        definition = ""
        version = 1
        status = "active"

        for line in lines:
            if line.startswith("思维模式:"):
                name = line.replace("思维模式:", "").strip()
            elif line.startswith("定义:"):
                definition = line.replace("定义:", "").strip()
            elif line.startswith("版本:"):
                version = int(line.replace("版本:", "").strip())
            elif line.startswith("状态:"):
                status = line.replace("状态:", "").strip()

        return ThinkingModel(
            name=name,
            definition=definition,
            applicable_conditions=[],
            historical_cases=[],
            version=version,
            status=status,
        )


class ThinkingModelExtractor:
    """思维模式提取器。

    从分析文本中提取可复用的思维框架。
    """

    def __init__(self, llm=None) -> None:
        """初始化提取器。

        Args:
            llm: LLM 实例。
        """
        self.llm = llm

    def extract(self, text: str, source: str = "") -> list[ThinkingModel]:
        """从文本中提取思维模式。

        Args:
            text: 分析文本。
            source: 来源标识。

        Returns:
            提取的思维模式列表。
        """
        if self.llm is None:
            # 无 LLM 时使用规则提取
            return self._extract_by_rules(text, source)

        return self._extract_by_llm(text, source)

    def _extract_by_rules(self, text: str, source: str) -> list[ThinkingModel]:
        """基于规则提取思维模式。"""
        models = []
        known_patterns = {
            "美林时钟": ["美林时钟", "经济周期", "复苏", "过热", "滞胀", "衰退"],
            "库存周期": ["库存周期", "主动补库", "被动补库", "主动去库", "被动去库"],
            "康波周期": ["康波周期", "长波", "技术革命"],
            "波浪理论": ["波浪理论", "五浪", "三浪", "调整浪"],
            "缠论": ["缠论", "中枢", "背驰", "分型"],
        }

        for name, keywords in known_patterns.items():
            if any(kw in text for kw in keywords):
                models.append(
                    ThinkingModel(
                        name=name,
                        definition=f"从资料中提取的{name}思维模式",
                        applicable_conditions=[],
                        historical_cases=[],
                        source=source,
                    )
                )

        return models

    def _extract_by_llm(self, text: str, source: str) -> list[ThinkingModel]:
        """基于 LLM 提取思维模式。"""
        system_prompt = """你是一位金融分析框架提取专家。

请从以下分析文本中提取可复用的思维模式（Thinking Model）。

输出 JSON 数组格式：
[
  {
    "name": "模式名称",
    "definition": "模式定义",
    "applicable_conditions": ["适用条件1", "适用条件2"],
    "historical_cases": [
      {"case": "案例描述", "outcome": "结果", "date": "日期"}
    ]
  }
]

如果没有可提取的模式，返回空数组 []。"""

        truncated = text[:4000] if len(text) > 4000 else text
        prompt = f"请提取思维模式：\n\n{truncated}"

        try:
            response = self.llm.complete(prompt, system_prompt=system_prompt)
            data = json.loads(response)
            models = []
            for item in data:
                models.append(
                    ThinkingModel(
                        name=item["name"],
                        definition=item["definition"],
                        applicable_conditions=item.get("applicable_conditions", []),
                        historical_cases=item.get("historical_cases", []),
                        source=source,
                    )
                )
            return models
        except Exception as e:
            logger.error(f"LLM 提取思维模式失败: {e}")
            return self._extract_by_rules(text, source)

    def validate_model(self, model: ThinkingModel) -> dict[str, Any]:
        """验证思维模式的完整性。

        Args:
            model: 思维模式实例。

        Returns:
            验证结果。
        """
        issues = []
        if not model.name:
            issues.append("模式名称为空")
        if not model.definition:
            issues.append("模式定义为空")
        if len(model.applicable_conditions) == 0:
            issues.append("未定义适用条件")
        if len(model.historical_cases) == 0:
            issues.append("缺少历史验证案例")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "completeness": max(0, 1 - len(issues) / 4),
        }
