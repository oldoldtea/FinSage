"""配置模块。

提供统一的配置加载和管理功能。
"""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


class Settings:
    """应用配置管理类。

    从 YAML 配置文件和环境变量加载配置，支持变量插值。
    """

    def __init__(self, config_path: str | None = None) -> None:
        """初始化配置。

        Args:
            config_path: 配置文件路径，默认为 config/settings.yaml。
        """
        load_dotenv()

        if config_path is None:
            config_path = Path(__file__).parent / "settings.yaml"

        self._config = self._load_yaml(config_path)

    def _load_yaml(self, path: str | Path) -> dict:
        """加载 YAML 文件并解析环境变量插值。

        Args:
            path: YAML 文件路径。

        Returns:
            解析后的配置字典。
        """
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        # 简单的环境变量插值: ${VAR:default}
        def replace_env_var(match):
            var_expr = match.group(1)
            if ":" in var_expr:
                var_name, default = var_expr.split(":", 1)
            else:
                var_name, default = var_expr, ""
            return os.getenv(var_name, default)

        import re

        content = re.sub(r"\$\{([^}]+)\}", replace_env_var, content)

        return yaml.safe_load(content) or {}

    def get(self, key: str, default: Any = None) -> Any:
        """通过点号分隔的路径获取配置值。

        Args:
            key: 配置键路径，如 "llm.provider"。
            default: 默认值。

        Returns:
            配置值或默认值。
        """
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    @property
    def llm_provider(self) -> str:
        """获取当前 LLM 提供商。"""
        return self.get("llm.provider", "kimi")

    @property
    def kimi_config(self) -> dict:
        """获取 Kimi LLM 配置。"""
        return self.get("llm.kimi", {})

    @property
    def local_config(self) -> dict:
        """获取本地 LLM 配置。"""
        return self.get("llm.local", {})

    @property
    def vector_db_path(self) -> str:
        """获取向量数据库路径。"""
        return self.get("knowledge.vector_db.path", "./chroma_db")

    @property
    def collection_name(self) -> str:
        """获取向量集合名称。"""
        return self.get("knowledge.vector_db.collection_name", "financial_knowledge")

    @property
    def embedding_model(self) -> str:
        """获取 Embedding 模型名称。"""
        return self.get("knowledge.embedding.model", "BAAI/bge-large-zh")

    @property
    def embedding_device(self) -> str:
        """获取 Embedding 运行设备。"""
        return self.get("knowledge.embedding.device", "cpu")

    @property
    def top_k(self) -> int:
        """获取检索 Top-K 数量。"""
        return self.get("analysis.top_k_retrieval", 5)

    @property
    def disclaimer(self) -> str:
        """获取免责声明。"""
        return self.get("app.disclaimer", "本分析仅供参考，不构成投资建议。")


# 全局配置实例
settings = Settings()
