"""数据备份与恢复单元测试。"""

import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from utils.backup import BackupError, DataBackupManager


class TestDataBackupManager:
    """测试数据备份管理器。"""

    @pytest.fixture
    def mgr(self, tmp_path):
        """创建使用临时目录的备份管理器。"""
        m = DataBackupManager(data_dir=str(tmp_path / "data"))
        m.backup_dir = tmp_path / "backups"
        m.backup_dir.mkdir(parents=True, exist_ok=True)
        return m

    def test_backup_empty_raises(self, mgr):
        """空数据目录应抛出异常。"""
        with pytest.raises(BackupError):
            mgr.backup()

    def test_backup_and_restore_zip(self, mgr, tmp_path):
        """测试 zip 格式备份与恢复。"""
        # 准备数据
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "results.db").write_text("fake db", encoding="utf-8")

        # 备份
        path = mgr.backup(format="zip")
        assert Path(path).exists()
        assert Path(path).suffix == ".zip"

        # 验证备份包含元数据
        with zipfile.ZipFile(path, "r") as zf:
            assert "backup_meta.json" in zf.namelist()
            meta = json.loads(zf.read("backup_meta.json").decode("utf-8"))
            assert meta["version"] == "1.0"
            assert meta["files_count"] >= 1

        # 恢复前清空
        restore_dir = tmp_path / "restore_target"
        restore_dir.mkdir(parents=True, exist_ok=True)

        # 恢复
        result = mgr.restore(path, target_dir=str(restore_dir))
        assert result["success"] is True
        assert result["restored_files"] >= 1
        assert (restore_dir / "results.db").exists()

    def test_backup_tar_gz(self, mgr, tmp_path):
        """测试 tar.gz 格式备份。"""
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "test.db").write_text("x", encoding="utf-8")

        path = mgr.backup(format="tar.gz")
        assert Path(path).exists()
        assert str(path).endswith(".tar.gz")

    def test_list_backups(self, mgr, tmp_path):
        """测试列出备份文件。"""
        # 创建一些假备份
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "a.db").write_text("x", encoding="utf-8")

        mgr.backup(format="zip")
        backups = mgr.list_backups()
        assert len(backups) >= 1
        assert "filename" in backups[0]
        assert "size_mb" in backups[0]

    def test_restore_dry_run(self, mgr, tmp_path):
        """测试恢复预览模式。"""
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "x.db").write_text("x", encoding="utf-8")

        path = mgr.backup(format="zip")
        result = mgr.restore(path, dry_run=True)
        assert result["dry_run"] is True
        assert result["restored_files"] >= 1
