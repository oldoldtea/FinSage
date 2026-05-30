"""数据备份与恢复管理模块。

提供全量数据打包、还原、列表功能，支持 SQLite + ChromaDB + Embedding 缓存。
"""

import json
import shutil
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from config import settings
from utils.logger import get_logger

logger = get_logger()


class BackupError(Exception):
    """备份操作异常。"""

    pass


class DataBackupManager:
    """数据备份管理器。

    统一管理 FinSage 所有持久化数据的备份与恢复：
    - SQLite 数据库（results, verification, iteration_log 等）
    - ChromaDB 向量库
    - Embedding 磁盘缓存
    """

    # 默认备份目录
    DEFAULT_BACKUP_DIR = "./backups"
    # 备份元数据文件名
    META_FILENAME = "backup_meta.json"

    def __init__(self, data_dir: str | None = None) -> None:
        """初始化备份管理器。

        Args:
            data_dir: 数据根目录，默认从配置读取。
        """
        self.data_dir = Path(data_dir or settings.data_dir)
        self.backup_dir = Path(self.DEFAULT_BACKUP_DIR)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def backup(
        self,
        output_path: str | None = None,
        format: str = "zip",
        include_chroma: bool = True,
        include_embeddings: bool = True,
    ) -> str:
        """创建全量数据备份。

        Args:
            output_path: 输出文件路径，为 None 时自动生成。
            format: 压缩格式（zip / tar.gz）。
            include_chroma: 是否包含 ChromaDB。
            include_embeddings: 是否包含 Embedding 缓存。

        Returns:
            备份文件绝对路径。

        Raises:
            BackupError: 备份失败。
        """
        if not self.data_dir.exists():
            raise BackupError(f"数据目录不存在: {self.data_dir}")

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        if output_path is None:
            suffix = ".zip" if format == "zip" else ".tar.gz"
            output_path = self.backup_dir / f"finsage_backup_{timestamp}{suffix}"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 收集需要备份的文件
        files_to_backup: list[tuple[Path, str]] = []  # (source, arcname)

        # SQLite 数据库
        for db_file in self.data_dir.glob("*.db"):
            files_to_backup.append((db_file, f"data/{db_file.name}"))

        # ChromaDB
        chroma_path = Path(settings.vector_db_path)
        if include_chroma and chroma_path.exists():
            for f in chroma_path.rglob("*"):
                if f.is_file():
                    arcname = f"chroma_db/{f.relative_to(chroma_path)}"
                    files_to_backup.append((f, arcname))

        # Embedding 缓存
        embed_dir = self.data_dir / "embeddings"
        if include_embeddings and embed_dir.exists():
            for f in embed_dir.rglob("*"):
                if f.is_file():
                    arcname = f"data/embeddings/{f.relative_to(embed_dir)}"
                    files_to_backup.append((f, arcname))

        if not files_to_backup:
            raise BackupError("没有可备份的数据文件")

        # 生成元数据
        meta = {
            "version": "1.0",
            "timestamp": timestamp,
            "format": format,
            "data_dir": str(self.data_dir),
            "files_count": len(files_to_backup),
            "includes": {
                "sqlite": True,
                "chroma_db": include_chroma and chroma_path.exists(),
                "embeddings": include_embeddings and embed_dir.exists(),
            },
        }

        try:
            if format == "zip":
                with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    # 写入元数据
                    zf.writestr(self.META_FILENAME, json.dumps(meta, ensure_ascii=False, indent=2))
                    for src, arcname in files_to_backup:
                        zf.write(src, arcname)
            else:
                with tarfile.open(output_path, "w:gz") as tf:
                    # 写入元数据（临时文件）
                    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
                        tmp.write(json.dumps(meta, ensure_ascii=False, indent=2))
                        tmp_path = tmp.name
                    tf.add(tmp_path, self.META_FILENAME)
                    Path(tmp_path).unlink()
                    for src, arcname in files_to_backup:
                        tf.add(src, arcname)

            logger.info(f"备份完成: {output_path} ({len(files_to_backup)} 个文件)")
            return str(output_path.resolve())

        except Exception as e:
            raise BackupError(f"备份失败: {e}") from e

    def restore(
        self,
        archive_path: str,
        target_dir: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """从备份文件恢复数据。

        Args:
            archive_path: 备份文件路径。
            target_dir: 恢复目标目录，默认使用当前 data_dir。
            dry_run: 仅预览，不实际写入。

        Returns:
            恢复结果统计字典。
        """
        archive_path = Path(archive_path)
        if not archive_path.exists():
            raise BackupError(f"备份文件不存在: {archive_path}")

        target = Path(target_dir or self.data_dir)

        # 读取元数据
        meta = self._read_meta(archive_path)
        logger.info(f"恢复备份: {archive_path} (创建于 {meta.get('timestamp', 'unknown')})")

        restored_files: list[str] = []

        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.filename == self.META_FILENAME:
                        continue
                    # 映射到目标目录
                    dest = self._map_restore_path(info.filename, target)
                    restored_files.append(str(dest))
                    if not dry_run:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.name == self.META_FILENAME:
                        continue
                    dest = self._map_restore_path(member.name, target)
                    restored_files.append(str(dest))
                    if not dry_run:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        f = tf.extractfile(member)
                        if f:
                            with open(dest, "wb") as dst:
                                shutil.copyfileobj(f, dst)

        result = {
            "success": True,
            "dry_run": dry_run,
            "target_dir": str(target),
            "restored_files": len(restored_files),
            "files": restored_files[:20],  # 仅列出前20个
        }

        if not dry_run:
            logger.info(f"恢复完成: {len(restored_files)} 个文件 -> {target}")
        else:
            logger.info(f"[预览] 将恢复 {len(restored_files)} 个文件 -> {target}")

        return result

    def list_backups(self, backup_dir: str | None = None) -> list[dict[str, Any]]:
        """列出备份文件及元数据。

        Args:
            backup_dir: 备份目录，默认使用 DEFAULT_BACKUP_DIR。

        Returns:
            备份信息列表。
        """
        directory = Path(backup_dir or self.backup_dir)
        if not directory.exists():
            return []

        backups: list[dict[str, Any]] = []
        for f in directory.iterdir():
            if f.suffix in (".zip", ".gz") and f.is_file():
                try:
                    meta = self._read_meta(f)
                    backups.append({
                        "filename": f.name,
                        "path": str(f),
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                        "created": meta.get("timestamp", "unknown"),
                        "files_count": meta.get("files_count", 0),
                        "includes": meta.get("includes", {}),
                    })
                except Exception as e:
                    logger.warning(f"读取备份元数据失败 ({f}): {e}")

        return sorted(backups, key=lambda x: x["created"], reverse=True)

    def _read_meta(self, archive_path: Path) -> dict[str, Any]:
        """从备份文件中读取元数据。"""
        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                try:
                    return json.loads(zf.read(self.META_FILENAME).decode("utf-8"))
                except KeyError:
                    return {}
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.name == self.META_FILENAME:
                        f = tf.extractfile(member)
                        if f:
                            return json.loads(f.read().decode("utf-8"))
                return {}

    def _map_restore_path(self, arcname: str, target_dir: Path) -> Path:
        """将备份内的文件路径映射到目标恢复路径。"""
        # 备份内路径格式: data/xxx.db 或 chroma_db/xxx
        if arcname.startswith("data/"):
            rel = arcname[5:]  # 去掉 "data/" 前缀
            return target_dir / rel
        elif arcname.startswith("chroma_db/"):
            rel = arcname[10:]
            chroma_target = Path(settings.vector_db_path)
            return chroma_target / rel
        else:
            return target_dir / arcname
