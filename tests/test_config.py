"""配置管理单元测试。"""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from config import Settings, settings


class TestSettings:
    """测试配置类。"""

    def test_load_yaml_basic(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("app:\n  name: Test\n  port: 8080\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("app.name") == "Test"
        assert s.get("app.port") == 8080

    def test_load_yaml_env_interpolation(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TEST_VAR", "hello")
        f = tmp_path / "config.yaml"
        f.write_text("message: ${TEST_VAR}\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("message") == "hello"

    def test_load_yaml_env_interpolation_with_default(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("message: ${MISSING_VAR:default_value}\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("message") == "default_value"

    def test_load_yaml_env_interpolation_empty_default(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text('message: "${MISSING_VAR:}"\n', encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("message") == ""

    def test_load_yaml_empty_file(self, tmp_path):
        f = tmp_path / "empty.yaml"
        f.write_text("", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("any.key", "default") == "default"

    def test_get_nested_missing(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("a:\n  b: 1\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("a.b.c", "fallback") == "fallback"
        assert s.get("x.y", None) is None

    def test_get_non_dict_middle(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("a: 1\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.get("a.b", "fallback") == "fallback"

    def test_default_config_path(self):
        """测试默认配置文件路径存在。"""
        s = Settings()
        assert s._config is not None
        assert isinstance(s._config, dict)

    def test_llm_provider_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("llm:\n  provider: local\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.llm_provider == "local"

    def test_llm_provider_default(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("llm:\n  model: test\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.llm_provider == "kimi"

    def test_kimi_config_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("llm:\n  kimi:\n    api_key: abc\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.kimi_config == {"api_key": "abc"}

    def test_local_config_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("llm:\n  local:\n    path: /model\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.local_config == {"path": "/model"}

    def test_vector_db_path_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("knowledge:\n  vector_db:\n    path: ./db\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.vector_db_path == "./db"

    def test_collection_name_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("knowledge:\n  vector_db:\n    collection_name: test\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.collection_name == "test"

    def test_embedding_model_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("knowledge:\n  embedding:\n    model: m1\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.embedding_model == "m1"

    def test_embedding_device_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("knowledge:\n  embedding:\n    device: cuda\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.embedding_device == "cuda"

    def test_top_k_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("analysis:\n  top_k_retrieval: 10\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.top_k == 10

    def test_disclaimer_property(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text("app:\n  disclaimer: custom\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.disclaimer == "custom"

    def test_storage_properties(self, tmp_path):
        f = tmp_path / "config.yaml"
        f.write_text(
            "knowledge:\n"
            "  vector_db:\n    batch_size: 500\n    embed_chunk_size: 250\n    doc_quota: 1000\n"
            "  indexer:\n    index_batch_size: 1000\n    checkpoint_interval: 5\n"
            "  embedder_cache:\n    enabled: false\n    batch_size: 25\n"
            "    flush_interval: 15\n    max_entries: 50000\n    max_size_gb: 5\n"
            "data_cache:\n  enabled: false\n  db_path: /tmp/cache.db\n"
            "  default_ttl: 600\n  max_entries: 5000\n",
            encoding="utf-8",
        )
        s = Settings(config_path=str(f))
        assert s.vector_db_batch_size == 500
        assert s.vector_db_embed_chunk_size == 250
        assert s.vector_db_doc_quota == 1000
        assert s.indexer_batch_size == 1000
        assert s.indexer_checkpoint_interval == 5
        assert s.embedder_cache_enabled is False
        assert s.embedder_cache_batch_size == 25
        assert s.embedder_cache_flush_interval == 15
        assert s.embedder_cache_max_entries == 50000
        assert s.embedder_cache_max_size_gb == 5
        assert s.data_cache_enabled is False
        assert s.data_cache_db_path == "/tmp/cache.db"
        assert s.data_cache_ttl == 600
        assert s.data_cache_max_entries == 5000

    def test_global_settings_instance(self):
        """测试全局 settings 实例可访问。"""
        assert isinstance(settings, Settings)

    def test_data_dir_property(self, tmp_path, monkeypatch):
        """测试数据目录属性。"""
        monkeypatch.setenv("FINSAGE_DATA_DIR", str(tmp_path / "mydata"))
        f = tmp_path / "config.yaml"
        f.write_text('app:\n  data_dir: "${FINSAGE_DATA_DIR:./data}"\n', encoding="utf-8")
        s = Settings(config_path=str(f))
        assert s.data_dir == (tmp_path / "mydata").resolve()

    def test_data_dir_default(self, tmp_path):
        """测试数据目录默认值。"""
        f = tmp_path / "config.yaml"
        f.write_text("app:\n  name: Test\n", encoding="utf-8")
        s = Settings(config_path=str(f))
        # 默认值为 ./data，在 tmp_path 下解析
        expected = (Path.cwd() / "data").resolve()
        assert s.data_dir == expected

    def test_get_db_path(self, tmp_path, monkeypatch):
        """测试数据库路径拼接。"""
        monkeypatch.setenv("FINSAGE_DATA_DIR", str(tmp_path / "dbroot"))
        f = tmp_path / "config.yaml"
        f.write_text('app:\n  data_dir: "${FINSAGE_DATA_DIR:./data}"\n', encoding="utf-8")
        s = Settings(config_path=str(f))
        db_path = s.get_db_path("test.db")
        assert db_path.name == "test.db"
        assert db_path.parent == (tmp_path / "dbroot").resolve()
        assert db_path.parent.exists()
