"""短线技术指标分析模块测试。"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime

from core.technical_analyzer import TechnicalAnalyzer


class TestTechnicalAnalyzer:
    """测试技术指标分析器。"""

    @pytest.fixture
    def analyzer(self):
        """提供分析器实例。"""
        return TechnicalAnalyzer()

    @pytest.fixture
    def sample_data(self):
        """提供模拟K线数据。"""
        np.random.seed(42)
        n = 30
        base = 100
        closes = [base]
        for i in range(1, n):
            closes.append(closes[-1] * (1 + np.random.normal(0.005, 0.02)))

        df = pd.DataFrame({
            'date': pd.date_range(end='2026-05-30', periods=n),
            'open': [c * (1 + np.random.normal(0, 0.005)) for c in closes],
            'high': [c * (1 + abs(np.random.normal(0, 0.01))) for c in closes],
            'low': [c * (1 - abs(np.random.normal(0, 0.01))) for c in closes],
            'close': closes,
            'volume': np.random.randint(100000, 500000, n),
        })
        return df

    @pytest.fixture
    def bullish_data(self):
        """提供明显的上涨趋势数据。"""
        n = 30
        closes = [100 + i * 2 for i in range(n)]  # 持续上涨
        df = pd.DataFrame({
            'date': pd.date_range(end='2026-05-30', periods=n),
            'open': [c - 1 for c in closes],
            'high': [c + 2 for c in closes],
            'low': [c - 2 for c in closes],
            'close': closes,
            'volume': [300000 + i * 5000 for i in range(n)],  # 放量上涨
        })
        return df

    @pytest.fixture
    def bearish_data(self):
        """提供明显的下跌趋势数据。"""
        n = 30
        closes = [160 - i * 2 for i in range(n)]  # 持续下跌
        df = pd.DataFrame({
            'date': pd.date_range(end='2026-05-30', periods=n),
            'open': [c + 1 for c in closes],
            'high': [c + 2 for c in closes],
            'low': [c - 2 for c in closes],
            'close': closes,
            'volume': [300000 - i * 3000 for i in range(n)],  # 缩量下跌
        })
        return df

    def test_analyze_basic(self, analyzer, sample_data):
        """测试基本分析功能。"""
        result = analyzer.analyze(sample_data)
        assert "error" not in result
        assert "price" in result
        assert "trend" in result
        assert "moving_averages" in result
        assert "volume" in result
        assert "momentum" in result
        assert "volatility" in result
        assert "support_resistance" in result
        assert "overall_score" in result
        assert "overall_rating" in result

    def test_analyze_empty_data(self, analyzer):
        """测试空数据。"""
        df = pd.DataFrame()
        result = analyzer.analyze(df)
        assert "error" in result

    def test_analyze_insufficient_data(self, analyzer):
        """测试数据不足。"""
        df = pd.DataFrame({
            'date': ['2026-05-01', '2026-05-02'],
            'open': [100, 101],
            'high': [102, 103],
            'low': [99, 100],
            'close': [101, 102],
            'volume': [100000, 200000],
        })
        result = analyzer.analyze(df)
        assert "error" in result

    def test_bullish_trend(self, analyzer, bullish_data):
        """测试上涨趋势识别。"""
        result = analyzer.analyze(bullish_data)
        trend = result["trend"]
        assert trend["direction"] == "强势上涨"
        assert trend["short_trend_pct"] > 0

        ma = result["moving_averages"]
        assert "多头" in ma["arrangement"] or "站上" in ma["arrangement"]

        # 综合评分应该偏高
        assert result["overall_score"] > 0

    def test_bearish_trend(self, analyzer, bearish_data):
        """测试下跌趋势识别。"""
        result = analyzer.analyze(bearish_data)
        trend = result["trend"]
        assert trend["direction"] == "下跌趋势"
        assert trend["short_trend_pct"] < 0

        ma = result["moving_averages"]
        assert "空头" in ma["arrangement"] or "跌破" in ma["arrangement"]

        # 综合评分应该偏低
        assert result["overall_score"] < 0

    def test_rsi_calculation(self, analyzer, sample_data):
        """测试RSI计算。"""
        result = analyzer.analyze(sample_data)
        momentum = result["momentum"]
        assert "rsi6" in momentum
        if momentum["rsi6"] is not None:
            assert 0 <= momentum["rsi6"] <= 100
            assert "rsi_signal" in momentum

    def test_macd_calculation(self, analyzer, sample_data):
        """测试MACD计算。"""
        result = analyzer.analyze(sample_data)
        momentum = result["momentum"]
        assert "macd_dif" in momentum
        assert "macd_dea" in momentum
        assert "macd_histogram" in momentum
        assert "macd_signal" in momentum

    def test_bollinger_bands(self, analyzer, sample_data):
        """测试布林带计算。"""
        result = analyzer.analyze(sample_data)
        volatility = result["volatility"]
        assert "boll_upper" in volatility
        assert "boll_mid" in volatility
        assert "boll_lower" in volatility
        assert "boll_position" in volatility
        # 验证布林带逻辑：upper > mid > lower
        assert volatility["boll_upper"] > volatility["boll_mid"] > volatility["boll_lower"]

    def test_support_resistance(self, analyzer, sample_data):
        """测试支撑阻力位。"""
        result = analyzer.analyze(sample_data)
        sr = result["support_resistance"]
        assert "nearest_resistance" in sr
        assert "nearest_support" in sr
        assert sr["nearest_resistance"] >= sr["nearest_support"]

    def test_time_alignment(self, analyzer, sample_data):
        """测试时间对齐功能。"""
        event_date = datetime(2026, 5, 25)
        result = analyzer.analyze(sample_data, event_date=event_date)
        
        # 数据范围应该在事件日期之前
        data_range = result["data_range"]
        end_date = pd.to_datetime(data_range["end"])
        assert end_date <= event_date

    def test_volume_analysis(self, analyzer, sample_data):
        """测试成交量分析。"""
        result = analyzer.analyze(sample_data)
        vol = result["volume"]
        assert "latest" in vol
        assert "avg_5" in vol
        assert "avg_20" in vol
        assert "ratio_5" in vol
        assert "price_volume_relation" in vol

    def test_overall_rating_scale(self, analyzer, sample_data):
        """测试综合评级范围。"""
        result = analyzer.analyze(sample_data)
        rating = result["overall_rating"]
        valid_ratings = ["强烈看多", "看多", "偏多看", "中性", "偏空看", "看空", "强烈看空"]
        assert rating in valid_ratings
        assert -100 <= result["overall_score"] <= 100
