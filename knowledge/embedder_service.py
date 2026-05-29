"""Embedding 服务化模块。

将 Embedding 模型加载独立为服务进程模式（模拟），
主进程无需加载模型，通过队列通信减少内存占用。

实际部署时可扩展为真正的独立进程/服务。
"""

import queue
import threading
import time
from typing import Any

import numpy as np

from knowledge.embedder import BaseEmbedder, EmbedderFactory
from utils.logger import get_logger

logger = get_logger()


class EmbedderServiceError(Exception):
    """Embedding 服务异常。"""

    pass


class EmbedRequest:
    """Embedding 请求。"""

    def __init__(self, texts: list[str], request_id: str = "") -> None:
        self.texts = texts
        self.request_id = request_id or f"req_{int(time.time() * 1000)}"
        self.response_queue: queue.Queue[Any] = queue.Queue()


class EmbedderService:
    """Embedding 服务。

    独立管理 Embedding 模型实例，通过请求队列处理编码任务。
    支持批量处理和并发控制。
    """

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        max_batch_size: int = 64,
        max_queue_size: int = 100,
    ) -> None:
        """初始化服务。

        Args:
            embedder: Embedding 模型实例，为 None 时自动创建。
            max_batch_size: 最大批处理大小。
            max_queue_size: 请求队列最大长度。
        """
        self._embedder = embedder
        self._max_batch_size = max_batch_size
        self._request_queue: queue.Queue[EmbedRequest] = queue.Queue(maxsize=max_queue_size)
        self._worker_thread: threading.Thread | None = None
        self._shutdown = False
        self._lock = threading.Lock()

    def start(self) -> None:
        """启动服务线程。"""
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                logger.warning("Embedding 服务已在运行")
                return

            self._shutdown = False
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()
            logger.info("Embedding 服务已启动")

    def stop(self) -> None:
        """停止服务线程。"""
        with self._lock:
            self._shutdown = True
            if self._worker_thread:
                self._worker_thread.join(timeout=5)
                logger.info("Embedding 服务已停止")

    def _get_embedder(self) -> BaseEmbedder:
        """懒加载模型。"""
        if self._embedder is None:
            logger.info("懒加载 Embedding 模型...")
            self._embedder = EmbedderFactory.create()
        return self._embedder

    def _worker_loop(self) -> None:
        """工作线程主循环。"""
        while not self._shutdown:
            try:
                # 批量收集请求
                requests: list[EmbedRequest] = []
                try:
                    req = self._request_queue.get(timeout=0.1)
                    requests.append(req)
                except queue.Empty:
                    continue

                # 收集更多请求（非阻塞）
                while len(requests) < self._max_batch_size:
                    try:
                        req = self._request_queue.get_nowait()
                        requests.append(req)
                    except queue.Empty:
                        break

                if requests:
                    self._process_batch(requests)

            except Exception as e:
                logger.error(f"Embedding 服务工作线程错误: {e}")

    def _process_batch(self, requests: list[EmbedRequest]) -> None:
        """处理批量请求。

        Args:
            requests: 请求列表。
        """
        try:
            embedder = self._get_embedder()

            # 合并所有文本
            all_texts: list[str] = []
            text_indices: list[tuple[int, int]] = []  # (start, end)
            start = 0

            for req in requests:
                all_texts.extend(req.texts)
                end = start + len(req.texts)
                text_indices.append((start, end))
                start = end

            # 批量编码
            logger.debug(f"Embedding 批量编码: {len(all_texts)} 条文本")
            embeddings = embedder.embed(all_texts)

            # 分发结果
            for i, req in enumerate(requests):
                s, e = text_indices[i]
                req_embeddings = embeddings[s:e]
                req.response_queue.put({"success": True, "embeddings": req_embeddings})

        except Exception as e:
            logger.error(f"批量编码失败: {e}")
            for req in requests:
                req.response_queue.put({"success": False, "error": str(e)})

    def embed(self, texts: list[str], timeout: float = 60.0) -> list[list[float]]:
        """编码文本（同步接口）。

        Args:
            texts: 文本列表。
            timeout: 超时时间（秒）。

        Returns:
            向量列表。

        Raises:
            EmbedderServiceError: 编码失败或超时。
        """
        if not self._worker_thread or not self._worker_thread.is_alive():
            self.start()

        req = EmbedRequest(texts)
        try:
            self._request_queue.put(req, timeout=timeout)
        except queue.Full:
            raise EmbedderServiceError("Embedding 服务队列已满")

        try:
            result = req.response_queue.get(timeout=timeout)
        except queue.Empty:
            raise EmbedderServiceError("Embedding 服务响应超时")

        if not result["success"]:
            raise EmbedderServiceError(f"编码失败: {result.get('error')}")

        return result["embeddings"]

    def embed_query(self, text: str, timeout: float = 60.0) -> list[float]:
        """单条查询编码。

        Args:
            text: 查询文本。
            timeout: 超时时间。

        Returns:
            向量。
        """
        embeddings = self.embed([text], timeout=timeout)
        return embeddings[0] if embeddings else []

    @property
    def dimension(self) -> int:
        """向量维度。"""
        return self._get_embedder().dimension

    @property
    def queue_size(self) -> int:
        """当前队列大小。"""
        return self._request_queue.qsize()


class SingletonEmbedderService:
    """Embedding 服务单例。"""

    _instance: EmbedderService | None = None
    _lock = threading.Lock()

    @classmethod
    def get_service(cls) -> EmbedderService:
        """获取全局服务实例。"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = EmbedderService()
                cls._instance.start()
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        """重置单例。"""
        with cls._lock:
            if cls._instance:
                cls._instance.stop()
                cls._instance = None
