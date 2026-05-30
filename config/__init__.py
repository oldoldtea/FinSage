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

    # --- 存储优化配置 ---

    @property
    def vector_db_batch_size(self) -> int:
        """向量库批量写入大小。"""
        return self.get("knowledge.vector_db.batch_size", 1000)

    @property
    def vector_db_embed_chunk_size(self) -> int:
        """流式编码 chunk 大小。"""
        return self.get("knowledge.vector_db.embed_chunk_size", 500)

    @property
    def vector_db_doc_quota(self) -> int:
        """文档数量配额。"""
        return self.get("knowledge.vector_db.doc_quota", 0)

    @property
    def indexer_batch_size(self) -> int:
        """索引器批量大小。"""
        return self.get("knowledge.indexer.index_batch_size", 2000)

    @property
    def indexer_checkpoint_interval(self) -> int:
        """索引器断点保存间隔。"""
        return self.get("knowledge.indexer.checkpoint_interval", 10)

    @property
    def embedder_cache_enabled(self) -> bool:
        """Embedding 缓存是否启用。"""
        return self.get("knowledge.embedder_cache.enabled", True)

    @property
    def embedder_cache_batch_size(self) -> int:
        """Embedding 缓存批大小。"""
        return self.get("knowledge.embedder_cache.batch_size", 50)

    @property
    def embedder_cache_flush_interval(self) -> int:
        """Embedding 缓存刷新间隔。"""
        return self.get("knowledge.embedder_cache.flush_interval", 30)

    @property
    def embedder_cache_max_entries(self) -> int:
        """Embedding 缓存最大条目数。"""
        return self.get("knowledge.embedder_cache.max_entries", 100000)

    @property
    def embedder_cache_max_size_gb(self) -> int:
        """Embedding 缓存最大大小（GB）。"""
        return self.get("knowledge.embedder_cache.max_size_gb", 10)

    @property
    def data_dir(self) -> Path:
        """获取数据根目录。"""
        return Path(self.get("app.data_dir", "./data")).resolve()

    def get_db_path(self, filename: str) -> Path:
        """获取数据库文件路径（自动拼接 data_dir）。

        Args:
            filename: 数据库文件名。

        Returns:
            完整路径。
        """
        path = self.data_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def data_cache_enabled(self) -> bool:
        """数据缓存是否启用。"""
        return self.get("data_cache.enabled", True)

    @property
    def data_cache_db_path(self) -> str | None:
        """数据缓存数据库路径。"""
        path = self.get("data_cache.db_path", "")
        return path if path else None

    @property
    def data_cache_ttl(self) -> int:
        """数据缓存默认 TTL。"""
        return self.get("data_cache.default_ttl", 300)

    @property
    def data_cache_max_entries(self) -> int:
        """数据缓存最大条目数。"""
        return self.get("data_cache.max_entries", 10000)


# 全局配置实例
settings = Settings()
