"""行业影响评估模块测试。"""

import pytest

from core.industry_impact import IndustryImpactAssessor


class TestIndustryImpactAssessor:
    """测试行业影响评估器。"""

    @pytest.fixture
    def assessor(self):
        """提供评估器实例。"""
        return IndustryImpactAssessor()

    def test_assess_basic(self, assessor):
        """测试基本评估功能。"""
        result = assessor.assess("固态电池技术突破", stock_code="300750", stock_name="宁德时代")
        assert "industry" in result
        assert "impact_direction" in result
        assert "impact_magnitude" in result
        assert "impact_score" in result
        assert "influence_level" in result
        assert "affected_segments" in result
        assert "chain_reaction" in result
        assert "time_horizon" in result
        assert "confidence" in result

    def test_detect_industry_semiconductor(self, assessor):
        """测试半导体行业识别。"""
        result = assessor.assess("中芯国际7nm芯片量产")
        assert result["industry"] == "半导体"

    def test_detect_industry_new_energy(self, assessor):
        """测试新能源行业识别。"""
        result = assessor.assess("光伏组件价格上涨")
        assert result["industry"] == "新能源"

    def test_detect_industry_new_energy_battery(self, assessor):
        """测试新能源-锂电池行业识别。"""
        result = assessor.assess("锂电池产能扩张")
        assert result["industry"] == "新能源"

    def test_detect_industry_auto(self, assessor):
        """测试汽车行业识别。"""
        result = assessor.assess("整车企业发布新车型")
        assert result["industry"] == "汽车"

    def test_detect_industry_bank(self, assessor):
        """测试银行业识别。"""
        result = assessor.assess("银行存款利率下调")
        assert result["industry"] == "银行"

    def test_detect_industry_real_estate(self, assessor):
        """测试房地产行业识别。"""
        result = assessor.assess("房地产新开工面积增长")
        assert result["industry"] == "房地产"

    def test_positive_direction(self, assessor):
        """测试正向影响识别。"""
        result = assessor.assess("国家出台新能源补贴政策")
        assert result["impact_direction"] == "正向"
        assert result["impact_score"] > 0

    def test_negative_direction(self, assessor):
        """测试负向影响识别。"""
        result = assessor.assess("环保限产导致钢铁企业停产")
        assert result["impact_direction"] == "负向"
        assert result["impact_score"] > 0  # 分数是绝对值

    def test_neutral_direction(self, assessor):
        """测试中性影响识别。"""
        result = assessor.assess("某公司召开年度股东大会")
        assert result["impact_direction"] == "中性"

    def test_national_level_impact(self, assessor):
        """测试国家级事件影响程度。"""
        result = assessor.assess("国务院发布半导体产业扶持政策")
        assert "国家级" in result["impact_magnitude"]
        assert result["impact_score"] >= 40

    def test_industry_level_impact(self, assessor):
        """测试行业级事件影响程度。"""
        result = assessor.assess("光伏行业协会发布产能预警")
        assert "行业级" in result["impact_magnitude"]

    def test_influence_level_s(self, assessor):
        """测试S级影响力（国家级+正向+技术面强）。"""
        result = assessor.assess(
            "国务院发布重大半导体产业扶持政策，行业迎来利好",
            technical_score=80
        )
        assert result["impact_score"] >= 60
        assert result["influence_level"] in ["S级（重大）", "A级（显著）"]

    def test_influence_level_a(self, assessor):
        """测试A级影响力。"""
        result = assessor.assess(
            "工信部发布行业规范，利好行业发展",
            technical_score=50
        )
        assert result["impact_score"] >= 40
        assert result["influence_level"] in ["A级（显著）", "B级（中等）"]

    def test_influence_level_c(self, assessor):
        """测试C级影响力。"""
        result = assessor.assess("某公司发布季度报告")
        assert result["influence_level"] in ["C级（轻微）", "D级（可忽略）"]

    def test_affected_segments(self, assessor):
        """测试受影响环节识别。"""
        result = assessor.assess("原材料价格上涨影响制造业")
        segments = result["affected_segments"]
        assert len(segments) > 0
        assert any("上游" in s for s in segments)

    def test_chain_reaction_positive(self, assessor):
        """测试正向产业链传导。"""
        result = assessor.assess("新能源汽车销量增长", industry="汽车")
        assert "→" in result["chain_reaction"]

    def test_chain_reaction_negative(self, assessor):
        """测试负向产业链传导。"""
        result = assessor.assess("房地产销售下滑", industry="房地产")
        assert "→" in result["chain_reaction"]

    def test_time_horizon_long(self, assessor):
        """测试长期影响时间维度。"""
        result = assessor.assess("国家发布五年规划")
        assert "长期" in result["time_horizon"]

    def test_time_horizon_short(self, assessor):
        """测试短期影响时间维度。"""
        result = assessor.assess("突发安全事故")
        assert "短期" in result["time_horizon"]

    def test_confidence_with_stock(self, assessor):
        """测试有股票代码时的置信度。"""
        result = assessor.assess("测试事件", stock_code="000001")
        assert result["confidence"] >= 0.7

    def test_confidence_without_stock(self, assessor):
        """测试无股票代码时的置信度。"""
        result = assessor.assess("测试事件")
        assert result["confidence"] >= 0.5

    def test_capacity_indicators(self, assessor):
        """测试产能指标返回。"""
        result = assessor.assess("半导体产能扩张", industry="半导体")
        indicators = result["capacity_indicators"]
        assert len(indicators) > 0
        assert "晶圆产能" in indicators

    def test_technical_score_integration(self, assessor):
        """测试技术面评分集成。"""
        result = assessor.assess(
            "利好消息", stock_code="000001", technical_score=60
        )
        # 技术面和技术面同向应该加分
        assert result["impact_score"] > 0

    def test_unknown_industry_fallback(self, assessor):
        """测试未知行业回退。"""
        result = assessor.assess("某抽象概念发布")
        assert result["industry"] == "其他"
        assert result["capacity_indicators"] == ["产能利用率", "订单增速", "库存水平"]
