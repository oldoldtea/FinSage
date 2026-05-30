"""Embedding 磁盘缓存模块。

基于内容哈希（SHA256）的 Embedding 缓存，避免重复编码。
缓存存储在 ~/.cache/finsage/embeddings/{model_name}/ 下。

优化特性：
- 文件锁支持并发安全（fcntl）
- 批量延迟写入 index.json（减少 IO）
- LRU 淘汰策略（限制缓存大小）
- 单例管理避免模型重复加载
"""

import fcntl
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from knowledge.embedder import BaseEmbedder, EmbedderFactory, LocalEmbedder
from utils.logger import get_logger

logger = get_logger()


class EmbedderCacheError(Exception):
    """Embedding 缓存异常。"""

    pass


class EmbeddingDiskCache:
    """Embedding 磁盘缓存。

    使用 SHA256(文本) 作为缓存键，将向量序列化为 numpy 文件存储。
    支持并发安全、批量延迟写入、LRU 淘汰。
    """

    # 默认配置
    DEFAULT_BATCH_SIZE = 50  # 累积多少条后统一写入 index
    DEFAULT_FLUSH_INTERVAL = 30  # 秒，最大延迟写入时间
    DEFAULT_MAX_ENTRIES = 100_000  # 最大缓存条目数
    DEFAULT_MAX_SIZE_GB = 10  # 最大缓存大小（GB）

    def __init__(
        self,
        cache_dir: str | None = None,
        model_name: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        flush_interval: int = DEFAULT_FLUSH_INTERVAL,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_size_gb: int = DEFAULT_MAX_SIZE_GB,
    ) -> None:
        """初始化缓存。

        Args:
            cache_dir: 缓存根目录，默认 ~/.cache/finsage/embeddings。
            model_name: 模型名称，用于子目录隔离。
            batch_size: index.json 延迟写入的批大小。
            flush_interval: index.json 最大延迟写入间隔（秒）。
            max_entries: 最大缓存条目数，超出时触发 LRU 淘汰。
            max_size_gb: 最大缓存大小（GB），超出时触发 LRU 淘汰。
        """
        if cache_dir is None:
            from config import settings
            cache_dir = settings.get_db_path("embeddings")
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name or "default"
        self._cache_path = self.cache_dir / self._sanitize_model_name(self.model_name)
        self._cache_path.mkdir(parents=True, exist_ok=True)

        self._index_file = self._cache_path / "index.json"
        self._lock_file = self._cache_path / ".lock"

        # 延迟写入配置
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self._max_entries = max_entries
        self._max_size_bytes = max_size_gb * 1024 * 1024 * 1024

        # 运行时状态
        self._index: dict[str, dict[str, Any]] = {}
        self._pending_writes: set[str] = set()
        self._pending_deletes: set[str] = set()
        self._last_flush = time.time()
        self._index_lock = threading.RLock()
        self._flush_lock = threading.Lock()

        # 加载索引
        self._load_index()
        logger.info(
            f"Embedding 缓存初始化: {self._cache_path} "
            f"(entries={len(self._index)}, max_entries={max_entries})"
        )

    @staticmethod
    def _sanitize_model_name(name: str) -> str:
        """清理模型名，使其适合作为目录名。"""
        return name.replace("/", "_").replace("\\", "_")

    def _acquire_lock(self) -> int:
        """获取文件锁（用于跨进程并发安全）。"""
        fd = os.open(str(self._lock_file), os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd

    def _release_lock(self, fd: int) -> None:
        """释放文件锁。"""
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    def _load_index(self) -> None:
        """加载缓存索引（带文件锁）。"""
        if not self._index_file.exists():
            return

        fd = self._acquire_lock()
        try:
            with open(self._index_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 迁移旧格式（字符串路径 -> dict）
            self._index = {}
            for k, v in data.items():
                if isinstance(v, str):
                    self._index[k] = {"path": v, "timestamp": 0, "size": 0}
                else:
                    self._index[k] = v
        except Exception as e:
            logger.warning(f"缓存索引加载失败: {e}")
            self._index = {}
        finally:
            self._release_lock(fd)

    def _save_index(self, force: bool = False) -> None:
        """保存缓存索引（带文件锁和延迟写入）。

        Args:
            force: 是否强制立即写入。
        """
        with self._flush_lock:
            now = time.time()
            should_flush = (
                force
                or len(self._pending_writes) >= self._batch_size
                or len(self._pending_deletes) >= self._batch_size
                or (now - self._last_flush) >= self._flush_interval
            )

            if not should_flush:
                return

            fd = self._acquire_lock()
            try:
                # 合并内存中的变更到磁盘
                disk_index = {}
                if self._index_file.exists():
                    with open(self._index_file, "r", encoding="utf-8") as f:
                        disk_index = json.load(f)
                    # 迁移旧格式
                    for k, v in list(disk_index.items()):
                        if isinstance(v, str):
                            disk_index[k] = {"path": v, "timestamp": 0, "size": 0}

                # 应用待写入
                for key in self._pending_writes:
                    if key in self._index:
                        disk_index[key] = self._index[key]

                # 应用待删除
                for key in self._pending_deletes:
                    disk_index.pop(key, None)

                # 写回磁盘
                with open(self._index_file, "w", encoding="utf-8") as f:
                    json.dump(disk_index, f, ensure_ascii=False)

                self._pending_writes.clear()
                self._pending_deletes.clear()
                self._last_flush = now
                logger.debug(f"缓存索引已刷新: {len(disk_index)} 条")
            except Exception as e:
                logger.warning(f"缓存索引保存失败: {e}")
            finally:
                self._release_lock(fd)

    @staticmethod
    def _compute_hash(text: str) -> str:
        """计算文本的 SHA256 哈希。"""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _get_cache_file(self, text_hash: str) -> Path:
        """获取缓存文件路径（按哈希前2位分目录）。"""
        return self._cache_path / text_hash[:2] / f"{text_hash}.npy"

    def _update_access_time(self, text_hash: str) -> None:
        """更新访问时间（用于 LRU）。"""
        with self._index_lock:
            if text_hash in self._index:
                self._index[text_hash]["timestamp"] = time.time()

    def _evict_if_needed(self) -> None:
        """检查并执行 LRU 淘汰。"""
        with self._index_lock:
            total_entries = len(self._index)
            total_size = sum(
                v.get("size", 0) for v in self._index.values()
            )

            # 检查是否需要淘汰
            need_evict = (
                total_entries > self._max_entries
                or total_size > self._max_size_bytes
            )

            if not need_evict:
                return

            # 按访问时间排序，淘汰最旧的
            sorted_items = sorted(
                self._index.items(),
                key=lambda x: x[1].get("timestamp", 0),
            )

            target_entries = int(self._max_entries * 0.8)
            target_size = int(self._max_size_bytes * 0.8)

            evicted = 0
            for text_hash, info in sorted_items:
                if total_entries <= target_entries and total_size <= target_size:
                    break

                cache_file = Path(info.get("path", ""))
                if cache_file.exists():
                    try:
                        file_size = cache_file.stat().st_size
                        cache_file.unlink()
                        total_size -= file_size
                    except Exception:
                        pass

                self._index.pop(text_hash, None)
                self._pending_deletes.add(text_hash)
                total_entries -= 1
                evicted += 1

            if evicted > 0:
                logger.info(f"LRU 淘汰: {evicted} 个缓存文件")
                self._save_index(force=True)

    def get(self, text: str) -> np.ndarray | None:
        """从缓存获取向量。

        Args:
            text: 原始文本。

        Returns:
            缓存的向量，未命中返回 None。
        """
        text_hash = self._compute_hash(text)

        with self._index_lock:
            if text_hash not in self._index:
                return None

            cache_file = Path(self._index[text_hash].get("path", ""))
            if not cache_file.exists():
                # 索引存在但文件丢失，清理索引
                self._index.pop(text_hash, None)
                self._pending_deletes.add(text_hash)
                return None

            try:
                vector = np.load(cache_file)
                self._update_access_time(text_hash)
                logger.debug(f"Embedding 缓存命中: {text[:30]}...")
                return vector
            except Exception as e:
                logger.warning(f"缓存读取失败: {e}")
                return None

    def set(self, text: str, vector: np.ndarray) -> None:
        """将向量写入缓存。

        Args:
            text: 原始文本。
            vector: 向量数组。
        """
        text_hash = self._compute_hash(text)
        cache_file = self._get_cache_file(text_hash)
        cache_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            np.save(cache_file, vector)
            file_size = cache_file.stat().st_size

            with self._index_lock:
                self._index[text_hash] = {
                    "path": str(cache_file),
                    "timestamp": time.time(),
                    "size": file_size,
                }
                self._pending_writes.add(text_hash)

            logger.debug(f"Embedding 缓存写入: {text[:30]}...")

            # 检查是否需要淘汰或刷新索引
            self._evict_if_needed()
            self._save_index()
        except Exception as e:
            logger.warning(f"缓存写入失败: {e}")

    def get_batch(self, texts: list[str]) -> tuple[list[np.ndarray | None], list[int]]:
        """批量从缓存获取。

        Args:
            texts: 文本列表。

        Returns:
            (向量列表, 未命中索引列表)。
        """
        vectors: list[np.ndarray | None] = []
        miss_indices: list[int] = []

        for i, text in enumerate(texts):
            cached = self.get(text)
            vectors.append(cached)
            if cached is None:
                miss_indices.append(i)

        return vectors, miss_indices

    def set_batch(self, texts: list[str], vectors: list[np.ndarray]) -> None:
        """批量写入缓存。

        Args:
            texts: 文本列表。
            vectors: 向量列表。
        """
        for text, vector in zip(texts, vectors):
            self.set(text, vector)

    def clear(self) -> int:
        """清空缓存。

        Returns:
            删除的文件数。
        """
        count = 0
        with self._index_lock:
            for info in self._index.values():
                cache_file = Path(info.get("path", ""))
                if cache_file.exists():
                    try:
                        cache_file.unlink()
                        count += 1
                    except Exception:
                        pass

            # 清理空子目录
            for subdir in self._cache_path.iterdir():
                if subdir.is_dir() and subdir.name not in ("index.json", ".lock"):
                    try:
                        subdir.rmdir()
                    except OSError:
                        pass

            self._index.clear()
            self._pending_writes.clear()
            self._pending_deletes.clear()

        self._save_index(force=True)
        logger.info(f"Embedding 缓存已清空: {count} 个文件")
        return count

    def get_stats(self) -> dict[str, Any]:
        """获取缓存统计。"""
        with self._index_lock:
            total_files = 0
            total_size = 0
            for info in self._index.values():
                cache_file = Path(info.get("path", ""))
                if cache_file.exists():
                    total_files += 1
                    total_size += cache_file.stat().st_size

            return {
                "cache_dir": str(self._cache_path),
                "model_name": self.model_name,
                "total_files": total_files,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "index_entries": len(self._index),
                "pending_writes": len(self._pending_writes),
                "max_entries": self._max_entries,
                "max_size_gb": self._max_size_bytes / (1024 * 1024 * 1024),
            }

    def flush(self) -> None:
        """强制刷新缓存索引到磁盘。"""
        self._save_index(force=True)


class CachedEmbedder(BaseEmbedder):
    """带缓存的 Embedding 包装器。

    包装任意 BaseEmbedder，添加磁盘缓存层。
    支持流式编码（大列表分 chunk 处理，避免 OOM）。
    """

    # 默认流式编码 chunk 大小
    DEFAULT_STREAM_CHUNK_SIZE = 500

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        cache: EmbeddingDiskCache | None = None,
        stream_chunk_size: int = DEFAULT_STREAM_CHUNK_SIZE,
    ) -> None:
        """初始化。

        Args:
            embedder: 底层 Embedder，为 None 时自动创建。
            cache: 缓存实例，为 None 时自动创建。
            stream_chunk_size: 流式编码的 chunk 大小。
        """
        self._embedder = embedder or EmbedderFactory.create()
        if cache is None:
            model_name = getattr(self._embedder, "model_name", "default")
            cache = EmbeddingDiskCache(model_name=model_name)
        self._cache = cache
        self._stream_chunk_size = stream_chunk_size

    @property
    def dimension(self) -> int:
        """向量维度。"""
        return self._embedder.dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量向量化（带缓存和流式处理）。

        对于大列表，自动分 chunk 处理以避免 OOM。
        """
        if not texts:
            return []

        # 小列表直接处理
        if len(texts) <= self._stream_chunk_size:
            return self._embed_chunk(texts)

        # 大列表流式分 chunk 处理
        logger.info(f"流式编码: {len(texts)} 条文本，chunk_size={self._stream_chunk_size}")
        all_results: list[list[float]] = []
        for i in range(0, len(texts), self._stream_chunk_size):
            chunk = texts[i : i + self._stream_chunk_size]
            chunk_results = self._embed_chunk(chunk)
            all_results.extend(chunk_results)

        return all_results

    def _embed_chunk(self, texts: list[str]) -> list[list[float]]:
        """处理单个 chunk 的向量化（带缓存）。"""
        # 1. 尝试从缓存获取
        cached_vectors, miss_indices = self._cache.get_batch(texts)

        if not miss_indices:
            # 全部命中
            return [v.tolist() for v in cached_vectors if v is not None]

        # 2. 对未命中的进行编码
        miss_texts = [texts[i] for i in miss_indices]
        logger.info(
            f"Embedding 缓存命中: {len(texts) - len(miss_indices)}/{len(texts)}"
        )

        try:
            new_embeddings = self._embedder.embed(miss_texts)
        except Exception as e:
            logger.error(f"底层 Embedder 编码失败: {e}")
            raise EmbedderCacheError(f"编码失败: {e}")

        # 3. 写入缓存
        new_arrays = [np.array(emb, dtype=np.float32) for emb in new_embeddings]
        self._cache.set_batch(miss_texts, new_arrays)

        # 4. 合并结果
        result: list[list[float]] = []
        miss_iter = iter(new_embeddings)
        for cached in cached_vectors:
            if cached is not None:
                result.append(cached.tolist())
            else:
                result.append(next(miss_iter))

        return result

    def embed_query(self, text: str) -> list[float]:
        """单条查询向量化（带缓存）。"""
        result = self.embed([text])
        return result[0] if result else []

    def flush_cache(self) -> None:
        """强制刷新缓存到磁盘。"""
        self._cache.flush()

    def get_cache_stats(self) -> dict[str, Any]:
        """获取缓存统计信息。"""
        return self._cache.get_stats()


class SingletonEmbedder:
    """Embedder 单例管理器。

    确保全局只有一个 Embedding 模型实例，避免重复加载。
    """

    _instance: BaseEmbedder | None = None
    _cached_instance: CachedEmbedder | None = None
    _lock = threading.Lock()

    @classmethod
    def get_embedder(cls, use_cache: bool = True) -> BaseEmbedder:
        """获取全局唯一的 Embedder 实例。

        Args:
            use_cache: 是否启用磁盘缓存。

        Returns:
            Embedder 实例。
        """
        with cls._lock:
            if use_cache:
                if cls._cached_instance is None:
                    base = cls._get_base_embedder()
                    cls._cached_instance = CachedEmbedder(embedder=base)
                    logger.info("CachedEmbedder 单例已创建")
                return cls._cached_instance
            else:
                return cls._get_base_embedder()

    @classmethod
    def _get_base_embedder(cls) -> BaseEmbedder:
        """获取基础 Embedder 单例。"""
        if cls._instance is None:
            cls._instance = EmbedderFactory.create()
            logger.info("BaseEmbedder 单例已创建")
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """重置单例（测试用）。"""
        with cls._lock:
            cls._instance = None
            cls._cached_instance = None
            logger.info("Embedder 单例已重置")
