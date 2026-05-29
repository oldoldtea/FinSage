"""Embedding 服务单元测试。"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from knowledge.embedder_service import EmbedRequest, EmbedderService, SingletonEmbedderService


class TestEmbedderService:
    """测试 Embedding 服务。"""

    @pytest.fixture
    def mock_service(self):
        """提供 Mock 服务。"""
        mock_embedder = MagicMock()
        mock_embedder.embed.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        mock_embedder.dimension = 3

        service = EmbedderService(embedder=mock_embedder, max_batch_size=10)
        service.start()
        yield service
        service.stop()

    def test_embed_single_request(self, mock_service):
        """测试单请求编码。"""
        result = mock_service.embed(["文本1", "文本2"])
        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.4, 0.5, 0.6]

    def test_embed_query(self, mock_service):
        """测试查询编码。"""
        result = mock_service.embed_query("查询")
        assert result == [0.1, 0.2, 0.3]

    def test_dimension(self, mock_service):
        """测试维度属性。"""
        assert mock_service.dimension == 3

    def test_batch_processing(self, mock_service):
        """测试批量处理。"""
        mock_service._embedder.embed.return_value = [
            [float(i), float(i + 1), float(i + 2)]
            for i in range(6)
        ]

        # 发送两个请求
        req1 = EmbedRequest(["A", "B"])
        req2 = EmbedRequest(["C", "D", "E", "F"])

        mock_service._request_queue.put(req1)
        mock_service._request_queue.put(req2)

        # 等待处理
        import time
        time.sleep(0.5)

        # 手动触发处理
        mock_service._process_batch([req1, req2])

        res1 = req1.response_queue.get(timeout=1)
        res2 = req2.response_queue.get(timeout=1)

        assert res1["success"] is True
        assert len(res1["embeddings"]) == 2
        assert res2["success"] is True
        assert len(res2["embeddings"]) == 4

    def test_service_start_stop(self):
        """测试启动停止。"""
        service = EmbedderService()
        service.start()
        assert service._worker_thread is not None
        assert service._worker_thread.is_alive()

        service.stop()
        assert not service._worker_thread.is_alive()

    def test_singleton(self):
        """测试单例。"""
        SingletonEmbedderService.reset()
        s1 = SingletonEmbedderService.get_service()
        s2 = SingletonEmbedderService.get_service()
        assert s1 is s2
        SingletonEmbedderService.reset()
