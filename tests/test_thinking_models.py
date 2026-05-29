"""思维模式模块单元测试。"""

import pytest

from knowledge.thinking_models import ThinkingModel, ThinkingModelStore, ThinkingModelExtractor


class TestThinkingModel:
    """测试思维模式实体。"""

    def test_init(self):
        """测试初始化。"""
        model = ThinkingModel(
            name="美林时钟",
            definition="经济周期分析框架",
            applicable_conditions=["经济周期明确"],
            historical_cases=[],
        )
        assert model.name == "美林时钟"
        assert model.status == "active"
        assert model.version == 1

    def test_to_dict(self):
        """测试序列化。"""
        model = ThinkingModel(
            name="测试模式",
            definition="测试定义",
            applicable_conditions=["条件1"],
            historical_cases=[{"case": "案例"}],
            version=2,
            status="deprecated",
        )
        data = model.to_dict()
        assert data["name"] == "测试模式"
        assert data["version"] == 2
        assert data["status"] == "deprecated"

    def test_from_dict(self):
        """测试反序列化。"""
        data = {
            "name": "库存周期",
            "definition": "库存周期分析",
            "applicable_conditions": ["制造业"],
            "historical_cases": [],
            "version": 1,
            "status": "active",
        }
        model = ThinkingModel.from_dict(data)
        assert model.name == "库存周期"
        assert model.is_active()

    def test_is_active(self):
        """测试状态检查。"""
        active = ThinkingModel("A", "D", [], [], status="active")
        deprecated = ThinkingModel("B", "D", [], [], status="deprecated")

        assert active.is_active()
        assert not deprecated.is_active()


class TestThinkingModelStore:
    """测试思维模式存储。"""

    @pytest.fixture
    def store(self, tmp_path):
        """创建临时存储。"""
        from knowledge.vector_store import VectorStore
        vs = VectorStore(
            db_path=str(tmp_path / "chroma"),
            collection_name="test_thinking_models",
        )
        return ThinkingModelStore(vector_store=vs)

    def test_save_and_find(self, store):
        """测试保存和查找。"""
        model = ThinkingModel(
            name="美林时钟",
            definition="经济周期分析框架",
            applicable_conditions=["经济周期明确"],
            historical_cases=[],
        )
        doc_id = store.save(model)
        assert doc_id == "美林时钟_v1"

        models = store.find_by_name("美林时钟")
        assert len(models) > 0
        assert models[0].name == "美林时钟"

    def test_find_active(self, store):
        """测试查找激活状态。"""
        model = ThinkingModel(
            name="波浪理论",
            definition="五浪上涨三浪调整",
            applicable_conditions=["趋势明确"],
            historical_cases=[],
            status="active",
        )
        store.save(model)

        active = store.find_active("波浪理论")
        assert active is not None
        assert active.name == "波浪理论"

    def test_deprecate(self, store):
        """测试废弃标记。"""
        model = ThinkingModel(
            name="测试废弃",
            definition="将被废弃的模式",
            applicable_conditions=[],
            historical_cases=[],
        )
        store.save(model)

        result = store.deprecate("测试废弃", 1, reason="已过时")
        assert result is True

        # 废弃后 find_active 应返回 None（因为唯一的 v1 被废弃为 v2）
        # 但 find_by_name 会返回所有版本
        all_models = store.find_by_name("测试废弃")
        assert len(all_models) >= 1
        assert any(m.status == "deprecated" for m in all_models)

        # 检查没有 active 状态的
        active_models = [m for m in all_models if m.is_active()]
        assert len(active_models) == 0

    def test_get_next_version(self, store):
        """测试版本号生成。"""
        assert store.get_next_version("新模式") == 1

        model = ThinkingModel(
            name="已有模式",
            definition="定义",
            applicable_conditions=[],
            historical_cases=[],
            version=3,
        )
        store.save(model)
        assert store.get_next_version("已有模式") == 4

    def test_list_all(self, store):
        """测试列出所有。"""
        model1 = ThinkingModel("M1", "D1", [], [], status="active")
        model2 = ThinkingModel("M2", "D2", [], [], status="deprecated")
        store.save(model1)
        store.save(model2)

        all_models = store.list_all()
        assert len(all_models) >= 2

        active_only = store.list_all(status="active")
        assert all(m.status == "active" for m in active_only)


class TestThinkingModelExtractor:
    """测试思维模式提取器。"""

    @pytest.fixture
    def extractor(self):
        """创建提取器（无 LLM）。"""
        return ThinkingModelExtractor(llm=None)

    def test_extract_by_rules(self, extractor):
        """测试规则提取。"""
        text = "根据美林时钟理论，当前经济处于复苏阶段，应该配置股票。"
        models = extractor.extract(text)

        assert len(models) > 0
        assert any(m.name == "美林时钟" for m in models)

    def test_extract_inventory_cycle(self, extractor):
        """测试库存周期提取。"""
        text = "目前处于主动补库阶段，库存周期上行。"
        models = extractor.extract(text)

        assert any(m.name == "库存周期" for m in models)

    def test_validate_model(self, extractor):
        """测试模式验证。"""
        valid_model = ThinkingModel(
            name="完整模式",
            definition="有定义",
            applicable_conditions=["有条件"],
            historical_cases=[{"case": "案例"}],
        )
        result = extractor.validate_model(valid_model)
        assert result["valid"] is True

        invalid_model = ThinkingModel(
            name="",
            definition="",
            applicable_conditions=[],
            historical_cases=[],
        )
        result = extractor.validate_model(invalid_model)
        assert result["valid"] is False
        assert len(result["issues"]) > 0
