"""LLM 缓存和重试机制单元测试。"""

import tempfile
import time
from unittest.mock import MagicMock, patch

import pytest
import requests

from core.llm_provider import LLMCache, LLMError, retry_with_backoff


class TestLLMCache:
    """测试 LLM 响应缓存。"""

    @pytest.fixture
    def temp_cache(self):
        """提供临时缓存实例。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(
                cache_db_path=f"{tmpdir}/llm_cache.db",
                default_ttl=2,
                max_entries=100,
            )
            yield cache
            cache.clear()

    def test_set_and_get(self, temp_cache):
        """测试基本写入和读取。"""
        messages = [{"role": "user", "content": "测试"}]
        temp_cache.set(messages, "moonshot-v1-8k", "响应内容")

        result = temp_cache.get(messages, "moonshot-v1-8k")
        assert result == "响应内容"

    def test_get_miss(self, temp_cache):
        """测试缓存未命中。"""
        messages = [{"role": "user", "content": "不存在"}]
        result = temp_cache.get(messages, "moonshot-v1-8k")
        assert result is None

    def test_ttl_expiration(self, temp_cache):
        """测试 TTL 过期。"""
        messages = [{"role": "user", "content": "过期测试"}]
        temp_cache.set(messages, "model", "内容", ttl=1)

        assert temp_cache.get(messages, "model") == "内容"
        time.sleep(2)
        assert temp_cache.get(messages, "model") is None

    def test_different_messages(self, temp_cache):
        """测试不同消息生成不同缓存键。"""
        msg1 = [{"role": "user", "content": "消息1"}]
        msg2 = [{"role": "user", "content": "消息2"}]

        temp_cache.set(msg1, "model", "响应1")
        temp_cache.set(msg2, "model", "响应2")

        assert temp_cache.get(msg1, "model") == "响应1"
        assert temp_cache.get(msg2, "model") == "响应2"

    def test_stats(self, temp_cache):
        """测试统计信息。"""
        messages = [{"role": "user", "content": "统计"}]
        temp_cache.set(messages, "model", "响应")

        # 命中
        temp_cache.get(messages, "model")
        # 未命中
        temp_cache.get([{"role": "user", "content": "不存在"}], "model")

        stats = temp_cache.get_stats()
        assert stats["hit_count"] == 1
        assert stats["miss_count"] == 1
        assert stats["hit_rate"] == 0.5

    def test_clear(self, temp_cache):
        """测试清空缓存。"""
        temp_cache.set([{"role": "user", "content": "1"}], "model", "a")
        temp_cache.set([{"role": "user", "content": "2"}], "model", "b")

        count = temp_cache.clear()
        assert count == 2


class TestRetryWithBackoff:
    """测试重试退避装饰器。"""

    def test_success_no_retry(self):
        """测试成功时不重试。"""
        call_count = [0]

        @retry_with_backoff(max_retries=3, base_delay=0.1)
        def success_func():
            call_count[0] += 1
            return "success"

        result = success_func()
        assert result == "success"
        assert call_count[0] == 1

    def test_retry_on_timeout(self):
        """测试超时后重试成功。"""
        call_count = [0]

        @retry_with_backoff(max_retries=3, base_delay=0.1)
        def flaky_func():
            call_count[0] += 1
            if call_count[0] < 3:
                raise requests.exceptions.Timeout("超时")
            return "success"

        result = flaky_func()
        assert result == "success"
        assert call_count[0] == 3

    def test_retry_exhausted(self):
        """测试重试次数耗尽后抛出异常。"""
        call_count = [0]

        @retry_with_backoff(max_retries=2, base_delay=0.1)
        def always_fail():
            call_count[0] += 1
            raise requests.exceptions.Timeout("超时")

        with pytest.raises(LLMError, match="超时"):
            always_fail()

        assert call_count[0] == 3  # 初始 + 2 次重试

    def test_no_retry_on_4xx(self):
        """测试 4xx 错误不重试。"""
        call_count = [0]

        @retry_with_backoff(max_retries=3, base_delay=0.1)
        def bad_request():
            call_count[0] += 1
            response = MagicMock()
            response.status_code = 400
            raise requests.exceptions.HTTPError("Bad Request", response=response)

        with pytest.raises(LLMError):
            bad_request()

        assert call_count[0] == 1  # 不重试

    def test_retry_on_5xx(self):
        """测试 5xx 错误重试。"""
        call_count = [0]

        @retry_with_backoff(max_retries=2, base_delay=0.1)
        def server_error():
            call_count[0] += 1
            if call_count[0] < 2:
                response = MagicMock()
                response.status_code = 503
                raise requests.exceptions.HTTPError("Service Unavailable", response=response)
            return "success"

        result = server_error()
        assert result == "success"
        assert call_count[0] == 2
