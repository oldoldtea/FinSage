"""多源数据采集器单元测试。"""

import pytest
from unittest.mock import MagicMock, patch

from data.collector import (
    AkShareDataSource,
    BaseDataSource,
    DataCollector,
    DataSourceError,
    TushareDataSource,
)


class TestBaseDataSource:
    """测试数据源抽象基类。"""

    def test_health_check_default(self):
        """测试默认健康检查返回 True。"""
        # 使用一个最小子类
        class DummySource(BaseDataSource):
            def get_realtime_quote(self, code):
                return {}
            def get_news(self, limit=20):
                return []
            def get_announcements(self, code, limit=10):
                return []

        src = DummySource("dummy")
        assert src.name == "dummy"
        assert src.priority == 99
        assert src.health_check() is True


class TestAkShareDataSource:
    """测试 AkShare 数据源。"""

    @pytest.fixture
    def ak_source(self):
        return AkShareDataSource()

    def test_init(self, ak_source):
        assert ak_source.name == "akshare"
        assert ak_source.priority == 1

    @patch("data.collector.ak.stock_zh_a_hist")
    def test_get_realtime_quote_success(self, mock_hist, ak_source):
        """测试获取行情成功（历史数据路径）。"""
        import pandas as pd
        mock_hist.return_value = pd.DataFrame({
            "日期": ["2024-01-01", "2024-01-02"],
            "收盘": [100.0, 105.0],
            "开盘": [99.0, 100.0],
            "成交量": [1000, 2000],
            "成交额": [100000.0, 200000.0],
        })
        result = ak_source.get_realtime_quote("600519")
        assert result["stock_code"] == "600519"
        assert result["latest_price"] == 105.0
        assert result["change_pct"] == 5.0
        assert result["source"] == "akshare"

    @patch("data.collector.ak.stock_zh_a_hist")
    @patch("data.collector.ak.stock_zh_a_spot_em")
    def test_get_realtime_quote_fallback(self, mock_spot, mock_hist, ak_source):
        """测试历史数据为空时降级到全市场接口。"""
        import pandas as pd
        mock_hist.return_value = pd.DataFrame()  # empty
        mock_spot.return_value = pd.DataFrame({
            "代码": ["600519"],
            "名称": ["茅台"],
            "最新价": [1800.0],
            "涨跌幅": [1.5],
            "涨跌额": [26.5],
            "成交量": [10000],
            "成交额": [18000000.0],
        })
        result = ak_source.get_realtime_quote("600519.SH")
        assert result["stock_code"] == "600519"
        assert result["latest_price"] == 1800.0

    @patch("data.collector.ak.stock_zh_a_hist")
    def test_get_realtime_quote_single_row(self, mock_hist, ak_source):
        """测试只有一行历史数据时避免 iloc[-2] 越界。"""
        import pandas as pd
        mock_hist.return_value = pd.DataFrame({
            "日期": ["2024-01-01"],
            "收盘": [100.0],
            "开盘": [99.0],
            "成交量": [1000],
            "成交额": [100000.0],
        })
        result = ak_source.get_realtime_quote("000001")
        assert result["change_pct"] == 0.0

    @patch("data.collector.ak.stock_zh_a_hist")
    def test_get_realtime_quote_prev_close_zero(self, mock_hist, ak_source):
        """测试前收盘价为 0 时避免除零。"""
        import pandas as pd
        mock_hist.return_value = pd.DataFrame({
            "日期": ["2024-01-01", "2024-01-02"],
            "收盘": [0.0, 100.0],
            "开盘": [0.0, 0.0],
            "成交量": [1000, 2000],
            "成交额": [100000.0, 200000.0],
        })
        result = ak_source.get_realtime_quote("600519")
        assert result["change_pct"] == 0.0

    @patch("data.collector.ak.stock_zh_a_hist")
    def test_get_realtime_quote_error(self, mock_hist, ak_source):
        """测试接口异常时抛出 DataSourceError。"""
        mock_hist.side_effect = Exception("network error")
        with pytest.raises(DataSourceError):
            ak_source.get_realtime_quote("600519")

    def test_get_realtime_quote_invalid_code(self, ak_source):
        """测试非法股票代码。"""
        with pytest.raises(Exception):
            ak_source.get_realtime_quote("abc")

    @patch("data.collector.ak.stock_news_em")
    def test_get_news_success(self, mock_news, ak_source):
        """测试获取新闻。"""
        import pandas as pd
        mock_news.return_value = pd.DataFrame({
            "title": ["新闻1", "新闻2"],
            "content": ["内容1", "内容2"],
            "url": ["http://a", "http://b"],
            "datetime": ["2024-01-01", "2024-01-02"],
        })
        news = ak_source.get_news(limit=2)
        assert len(news) == 2
        assert news[0]["title"] == "新闻1"

    @patch("data.collector.ak.stock_news_em")
    def test_get_news_error(self, mock_news, ak_source):
        """测试获取新闻失败时返回空列表。"""
        mock_news.side_effect = Exception("error")
        news = ak_source.get_news()
        assert news == []

    @patch("data.collector.ak.stock_notice_report")
    def test_get_announcements_success(self, mock_announce, ak_source):
        """测试获取公告。"""
        import pandas as pd
        mock_announce.return_value = pd.DataFrame({
            "公告标题": ["公告1"],
            "公告类型": ["年报"],
            "公告链接": ["http://a"],
            "公告日期": ["2024-01-01"],
        })
        anns = ak_source.get_announcements("600519", limit=1)
        assert len(anns) == 1
        assert anns[0]["title"] == "公告1"

    @patch("data.collector.ak.stock_notice_report")
    def test_get_announcements_error(self, mock_announce, ak_source):
        """测试获取公告失败时返回空列表。"""
        mock_announce.side_effect = Exception("error")
        anns = ak_source.get_announcements("600519")
        assert anns == []

    @patch("data.collector.ak.stock_zh_index_daily")
    def test_health_check_success(self, mock_index, ak_source):
        mock_index.return_value = None
        assert ak_source.health_check() is True

    @patch("data.collector.ak.stock_zh_index_daily")
    def test_health_check_failure(self, mock_index, ak_source):
        mock_index.side_effect = Exception("fail")
        assert ak_source.health_check() is False


class TestTushareDataSource:
    """测试 Tushare 数据源。"""

    def test_init_no_token(self):
        src = TushareDataSource()
        assert src.name == "tushare"
        assert src.priority == 2
        assert src._pro is None

    @patch("data.collector.ts.set_token")
    @patch("data.collector.ts.pro_api")
    def test_init_with_token(self, mock_api, mock_set_token):
        mock_api.return_value = MagicMock()
        src = TushareDataSource(token="test_token")
        assert src._pro is not None

    def test_get_realtime_quote_not_initialized(self):
        src = TushareDataSource()
        with pytest.raises(DataSourceError, match="未初始化"):
            src.get_realtime_quote("600519")

    @patch("data.collector.ts.set_token")
    @patch("data.collector.ts.pro_api")
    def test_get_realtime_quote_success(self, mock_api, mock_set_token):
        import pandas as pd
        pro = MagicMock()
        pro.daily.return_value = pd.DataFrame({
            "close": [100.0],
            "pre_close": [99.0],
            "vol": [10000],
            "amount": [1000000.0],
            "trade_date": ["20240101"],
        })
        mock_api.return_value = pro
        src = TushareDataSource(token="tk")
        result = src.get_realtime_quote("600519")
        assert result["latest_price"] == 100.0
        assert result["change_pct"] == pytest.approx(1.01, rel=0.01)

    @patch("data.collector.ts.set_token")
    @patch("data.collector.ts.pro_api")
    def test_get_realtime_quote_empty(self, mock_api, mock_set_token):
        import pandas as pd
        pro = MagicMock()
        pro.daily.return_value = pd.DataFrame()
        mock_api.return_value = pro
        src = TushareDataSource(token="tk")
        with pytest.raises(DataSourceError, match="未找到"):
            src.get_realtime_quote("600519")

    @patch("data.collector.ts.set_token")
    @patch("data.collector.ts.pro_api")
    def test_get_news(self, mock_api, mock_set_token):
        pro = MagicMock()
        mock_api.return_value = pro
        src = TushareDataSource(token="tk")
        news = src.get_news(limit=10)
        assert news == []

    @patch("data.collector.ts.set_token")
    @patch("data.collector.ts.pro_api")
    def test_get_announcements_success(self, mock_api, mock_set_token):
        import pandas as pd
        pro = MagicMock()
        pro.anns.return_value = pd.DataFrame({
            "title": ["公告1"],
            "type": ["年报"],
            "url": ["http://a"],
            "ann_date": ["20240101"],
        })
        mock_api.return_value = pro
        src = TushareDataSource(token="tk")
        anns = src.get_announcements("600519", limit=1)
        assert len(anns) == 1

    @patch("data.collector.ts.set_token")
    @patch("data.collector.ts.pro_api")
    def test_get_announcements_empty(self, mock_api, mock_set_token):
        import pandas as pd
        pro = MagicMock()
        pro.anns.return_value = pd.DataFrame()
        mock_api.return_value = pro
        src = TushareDataSource(token="tk")
        anns = src.get_announcements("600519")
        assert anns == []

    def test_health_check(self):
        src = TushareDataSource()
        assert src.health_check() is False
        src._pro = MagicMock()
        assert src.health_check() is True


class TestDataCollector:
    """测试数据采集器。"""

    @pytest.fixture
    def collector(self):
        c = DataCollector()
        c._sources = []
        return c

    def test_register(self, collector):
        src1 = MagicMock()
        src1.priority = 2
        src2 = MagicMock()
        src2.priority = 1
        collector.register(src1)
        collector.register(src2)
        assert collector._sources[0].priority == 1
        assert collector._sources[1].priority == 2

    def test_get_realtime_quote_success(self, collector):
        src = MagicMock()
        src.name = "src1"
        src.get_realtime_quote.return_value = {"price": 100}
        collector.register(src)
        result = collector.get_realtime_quote("600519")
        assert result["price"] == 100

    def test_get_realtime_quote_all_fail(self, collector):
        src = MagicMock()
        src.name = "src1"
        src.get_realtime_quote.side_effect = Exception("fail")
        collector.register(src)
        with pytest.raises(DataSourceError, match="所有数据源均失败"):
            collector.get_realtime_quote("600519")

    def test_get_news_success(self, collector):
        src = MagicMock()
        src.get_news.return_value = [{"title": "t1"}]
        collector.register(src)
        news = collector.get_news(limit=5)
        assert len(news) == 1

    def test_get_news_empty_then_fallback(self, collector):
        src1 = MagicMock()
        src1.priority = 1
        src1.get_news.return_value = []
        src2 = MagicMock()
        src2.priority = 2
        src2.get_news.return_value = [{"title": "t2"}]
        collector.register(src1)
        collector.register(src2)
        news = collector.get_news()
        assert news[0]["title"] == "t2"

    def test_get_news_all_fail(self, collector):
        src = MagicMock()
        src.get_news.side_effect = Exception("fail")
        collector.register(src)
        assert collector.get_news() == []

    def test_get_announcements_success(self, collector):
        src = MagicMock()
        src.get_announcements.return_value = [{"title": "a1"}]
        collector.register(src)
        anns = collector.get_announcements("600519")
        assert len(anns) == 1

    def test_get_announcements_all_fail(self, collector):
        src = MagicMock()
        src.get_announcements.side_effect = Exception("fail")
        collector.register(src)
        assert collector.get_announcements("600519") == []

    @patch.object(AkShareDataSource, "health_check", return_value=True)
    def test_register_default_sources_akshare(self, mock_hc):
        c = DataCollector()
        assert any(s.name == "akshare" for s in c._sources)

    @patch.object(AkShareDataSource, "health_check", return_value=False)
    def test_register_default_sources_akshare_unavailable(self, mock_hc):
        c = DataCollector()
        assert not any(s.name == "akshare" for s in c._sources)
