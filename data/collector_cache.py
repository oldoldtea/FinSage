"""数据采集本地缓存模块。

为 DataCollector 提供 SQLite 本地缓存层，减少重复 API 调用。
支持 TTL 过期策略和自动清理。
"""

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class DataCacheError(Exception):
    """数据缓存异常。"""

    pass


class DataCache:
    """数据采集本地缓存。

    使用 SQLite 存储 API 响应结果，支持 TTL 过期和自动清理。
    """

    def __init__(
        self,
        cache_db_path: str | None = None,
        default_ttl: int = 300,
        max_entries: int = 10000,
    ) -> None:
        """初始化缓存。

        Args:
            cache_db_path: 缓存数据库路径，默认 ~/.cache/finsage/data_cache.db。
            default_ttl: 默认缓存过期时间（秒）。
            max_entries: 最大缓存条目数。
        """
        if cache_db_path is None:
            from config import settings
            cache_db_path = settings.get_db_path("data_cache.db")
        self._db_path = Path(cache_db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_ttl = default_ttl
        self._max_entries = max_entries
        self._lock = threading.RLock()

        self._init_db()
        logger.info(f"数据缓存初始化: {self._db_path} (ttl={default_ttl}s)")

    def _init_db(self) -> None:
        """初始化数据库表结构。"""
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_source ON cache(source)
            """)
            conn.commit()

    @staticmethod
    def _make_key(source: str, method: str, params: dict[str, Any]) -> str:
        """生成缓存键。

        Args:
            source: 数据源名称。
            method: 方法名称。
            params: 参数字典。

        Returns:
            MD5 哈希键。
        """
        key_str = f"{source}:{method}:{json.dumps(params, sort_keys=True)}"
        return hashlib.md5(key_str.encode("utf-8")).hexdigest()

    def get(
        self,
        source: str,
        method: str,
        params: dict[str, Any],
    ) -> Any | None:
        """从缓存获取数据。

        Args:
            source: 数据源名称。
            method: 方法名称。
            params: 参数字典。

        Returns:
            缓存数据，过期或未命中返回 None。
        """
        key = self._make_key(source, method, params)
        now = time.time()

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    row = conn.execute(
                        "SELECT data, expires_at FROM cache WHERE key = ?",
                        (key,),
                    ).fetchone()

                    if row is None:
                        return None

                    data_str, expires_at = row
                    if expires_at < now:
                        # 已过期，删除
                        conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                        conn.commit()
                        return None

                    logger.debug(f"数据缓存命中: {source}.{method}")
                    return json.loads(data_str)
            except Exception as e:
                logger.warning(f"缓存读取失败: {e}")
                return None

    def set(
        self,
        source: str,
        method: str,
        params: dict[str, Any],
        data: Any,
        ttl: int | None = None,
    ) -> None:
        """写入缓存。

        Args:
            source: 数据源名称。
            method: 方法名称。
            params: 参数字典。
            data: 缓存数据。
            ttl: 过期时间（秒），None 使用默认值。
        """
        key = self._make_key(source, method, params)
        ttl = ttl or self._default_ttl
        now = time.time()
        expires_at = now + ttl

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO cache (key, data, source, created_at, expires_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (key, json.dumps(data, ensure_ascii=False), source, now, expires_at),
                    )
                    conn.commit()
                    logger.debug(f"数据缓存写入: {source}.{method}")

                    # 检查并清理过期/超限数据
                    self._cleanup(conn)
            except Exception as e:
                logger.warning(f"缓存写入失败: {e}")

    def _cleanup(self, conn: sqlite3.Connection) -> None:
        """清理过期和超限的缓存数据。

        Args:
            conn: 数据库连接。
        """
        now = time.time()

        # 删除过期数据
        cursor = conn.execute(
            "DELETE FROM cache WHERE expires_at < ?",
            (now,),
        )
        expired_count = cursor.rowcount

        # 检查总条目数
        count_row = conn.execute("SELECT COUNT(*) FROM cache").fetchone()
        total_count = count_row[0] if count_row else 0

        # 如果超出限制，删除最旧的
        if total_count > self._max_entries:
            to_delete = total_count - int(self._max_entries * 0.8)
            conn.execute(
                """
                DELETE FROM cache WHERE key IN (
                    SELECT key FROM cache ORDER BY created_at ASC LIMIT ?
                )
                """,
                (to_delete,),
            )
            logger.info(f"缓存清理: 删除 {expired_count} 条过期 + {to_delete} 条超限")
        elif expired_count > 0:
            logger.debug(f"缓存清理: 删除 {expired_count} 条过期")

        conn.commit()

    def clear(self) -> int:
        """清空缓存。

        Returns:
            删除的条目数。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute("DELETE FROM cache")
                    conn.commit()
                    count = cursor.rowcount
                    logger.info(f"数据缓存已清空: {count} 条")
                    return count
            except Exception as e:
                logger.warning(f"缓存清空失败: {e}")
                return 0

    def clear_source(self, source: str) -> int:
        """清空指定数据源的缓存。

        Args:
            source: 数据源名称。

        Returns:
            删除的条目数。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute(
                        "DELETE FROM cache WHERE source = ?",
                        (source,),
                    )
                    conn.commit()
                    count = cursor.rowcount
                    logger.info(f"数据源 {source} 缓存已清空: {count} 条")
                    return count
            except Exception as e:
                logger.warning(f"缓存清空失败: {e}")
                return 0

    def get_stats(self) -> dict[str, Any]:
        """获取缓存统计信息。

        Returns:
            统计字典。
        """
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
                    expired = conn.execute(
                        "SELECT COUNT(*) FROM cache WHERE expires_at < ?",
                        (time.time(),),
                    ).fetchone()[0]
                    sources = conn.execute(
                        "SELECT source, COUNT(*) FROM cache GROUP BY source"
                    ).fetchall()

                    return {
                        "db_path": str(self._db_path),
                        "total_entries": total,
                        "expired_entries": expired,
                        "max_entries": self._max_entries,
                        "default_ttl": self._default_ttl,
                        "sources": {s: c for s, c in sources},
                    }
            except Exception as e:
                logger.warning(f"统计获取失败: {e}")
                return {
                    "db_path": str(self._db_path),
                    "total_entries": 0,
                    "error": str(e),
                }

    def export_to_json(self, output_path: str) -> int:
        """导出所有缓存记录到 JSON 文件。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM cache").fetchall()
                    data = [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"导出缓存失败: {e}")
                return 0
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"DataCache 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入缓存记录。"""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    for item in data:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO cache
                            (key, source, data, created_at, expires_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                item.get("key", ""),
                                item.get("source", ""),
                                item.get("data", ""),
                                item.get("created_at", 0.0),
                                item.get("expires_at", 0.0),
                            ),
                        )
                        count += 1
                    conn.commit()
            except Exception as e:
                logger.warning(f"导入缓存失败: {e}")
        logger.info(f"DataCache 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count
