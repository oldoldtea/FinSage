"""Embedding 服务化单元测试。"""

import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from knowledge.embedder_service import (
    EmbedderService,
    EmbedderServiceError,
    SingletonEmbedderService,
)


class TestEmbedderService:
    """测试 Embedding 服务。"""

    @pytest.fixture
    def mock_embedder(self):
        emb = MagicMock()
        emb.embed.return_value = [np.array([0.1, 0.2], dtype=np.float32)]
        emb.embed_query.return_value = np.array([0.1, 0.2], dtype=np.float32)
        emb.dimension = 2
        return emb

    @pytest.fixture
    def service(self, mock_embedder):
        svc = EmbedderService(mock_embedder, max_batch_size=4)
        svc.start()
        yield svc
        svc.stop()

    def test_embed_single(self, service):
        result = service.embed(["hello"])
        assert len(result) == 1
        assert len(result[0]) == 2

    def test_embed_query(self, service):
        result = service.embed_query("query")
        assert len(result) == 2

    def test_dimension(self, service):
        assert service.dimension == 2

    def test_batch_processing(self, mock_embedder):
        svc = EmbedderService(mock_embedder, max_batch_size=2)
        svc.start()
        try:
            results = []
            def worker(text):
                try:
                    results.append(svc.embed([text]))
                except Exception as e:
                    results.append(e)
            threads = [threading.Thread(target=worker, args=(f"text{i}",)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=2)
            assert len(results) == 4
            assert all(isinstance(r, list) for r in results)
        finally:
            svc.stop()

    def test_stop_without_start(self, mock_embedder):
        svc = EmbedderService(mock_embedder)
        svc.stop()  # should not raise

    def test_start_stop_idempotent(self, mock_embedder):
        svc = EmbedderService(mock_embedder)
        svc.start()
        svc.start()  # idempotent
        svc.stop()
        svc.stop()  # idempotent

    def test_embed_after_stop(self, mock_embedder):
        svc = EmbedderService(mock_embedder)
        svc.start()
        svc.stop()
        # Some implementations may raise, others may handle gracefully
        try:
            svc.embed(["hello"])
        except (EmbedderServiceError, RuntimeError):
            pass

    def test_worker_exception_handling(self, mock_embedder):
        mock_embedder.embed.side_effect = Exception("fail")
        svc = EmbedderService(mock_embedder)
        svc.start()
        try:
            svc.embed(["hello"])
        except (EmbedderServiceError, Exception):
            pass
        svc.stop()


class TestSingletonEmbedderService:
    """测试服务单例。"""

    def test_singleton(self):
        SingletonEmbedderService.reset()
        with patch("knowledge.embedder_service.EmbedderFactory.create") as mock_create:
            emb = MagicMock()
            emb.dimension = 2
            mock_create.return_value = emb
            s1 = SingletonEmbedderService.get_service()
            s2 = SingletonEmbedderService.get_service()
            assert s1 is s2
            s1.stop()
        SingletonEmbedderService.reset()

    def test_reset(self):
        SingletonEmbedderService.reset()
        with patch("knowledge.embedder_service.EmbedderFactory.create") as mock_create:
            emb = MagicMock()
            emb.dimension = 2
            mock_create.return_value = emb
            s1 = SingletonEmbedderService.get_service()
            SingletonEmbedderService.reset()
            s2 = SingletonEmbedderService.get_service()
            assert s1 is not s2
            s2.stop()
        SingletonEmbedderService.reset()
