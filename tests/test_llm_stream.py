"""LLM 流式输出单元测试。"""

from unittest.mock import MagicMock, patch

import pytest

from core.llm_provider import BaseLLM, KimiLLM, LLMError


class TestLLMStream:
    """测试 LLM 流式输出。"""

    def test_base_llm_stream_fallback(self):
        """测试基类流式回退到非流式。"""

        class MockLLM(BaseLLM):
            def _chat_impl(self, messages, **kwargs):
                return "完整响应"

        llm = MockLLM()
        chunks = list(llm.chat_stream([{"role": "user", "content": "hi"}]))
        assert chunks == ["完整响应"]

    def test_kimi_stream_no_api_key(self):
        """测试无 API Key 时流式抛出异常。"""
        from unittest.mock import patch
        with patch("core.llm_provider.settings") as mock_settings:
            mock_settings.kimi_config = {"api_key": "", "base_url": "http://test", "model": "m"}
            llm = KimiLLM()
            with pytest.raises(LLMError, match="未配置"):
                list(llm.chat_stream([{"role": "user", "content": "hi"}]))

    def test_kimi_stream_mock_response(self):
        """测试模拟流式响应。"""
        llm = KimiLLM(api_key="test_key")

        # 模拟 SSE 流
        mock_response = MagicMock()
        mock_response.iter_lines.return_value = [
            b'data: {"choices": [{"delta": {"content": "Hello"}}]}',
            b'data: {"choices": [{"delta": {"content": " World"}}]}',
            b'data: [DONE]',
        ]
        mock_response.raise_for_status = MagicMock()

        with patch("requests.post", return_value=mock_response):
            chunks = list(llm.chat_stream([{"role": "user", "content": "hi"}]))

        assert chunks == ["Hello", " World"]

    def test_kimi_stream_empty_chunks(self):
        """测试空 chunk 过滤。"""
        llm = KimiLLM(api_key="test_key")

        mock_response = MagicMock()
        mock_response.iter_lines.return_value = [
            b'',  # 空行
            b'data: {"choices": [{"delta": {"content": ""}}]}',  # 空内容
            b'data: {"choices": [{"delta": {"content": "Hi"}}]}',
            b'data: [DONE]',
        ]
        mock_response.raise_for_status = MagicMock()

        with patch("requests.post", return_value=mock_response):
            chunks = list(llm.chat_stream([{"role": "user", "content": "hi"}]))

        assert chunks == ["Hi"]

    def test_kimi_stream_request_error(self):
        """测试流式请求错误。"""
        llm = KimiLLM(api_key="test_key")

        with patch("requests.post", side_effect=LLMError("网络错误")):
            with pytest.raises(LLMError):
                list(llm.chat_stream([{"role": "user", "content": "hi"}]))
