"""日志配置单元测试。"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger as loguru_logger

from utils.logger import get_logger, setup_logger


class TestSetupLogger:
    """测试日志配置。"""

    def test_setup_logger_console_only(self):
        """测试仅控制台输出。"""
        with patch.object(loguru_logger, "remove") as mock_remove:
            with patch.object(loguru_logger, "add") as mock_add:
                setup_logger(log_level="DEBUG")
                mock_remove.assert_called_once()
                assert mock_add.call_count == 1
                args = mock_add.call_args_list[0]
                call_kwargs = args.kwargs
                assert call_kwargs["level"] == "DEBUG"
                assert args.args[0] == sys.stderr

    def test_setup_logger_with_file(self, tmp_path):
        """测试带文件输出。"""
        log_file = tmp_path / "test.log"
        with patch.object(loguru_logger, "remove"):
            with patch.object(loguru_logger, "add") as mock_add:
                setup_logger(log_level="INFO", log_file=str(log_file), rotation="1 MB", retention="1 day")
                assert mock_add.call_count == 2
                file_call = mock_add.call_args_list[1]
                assert file_call.args[0] == str(log_file)
                assert file_call.kwargs["rotation"] == "1 MB"
                assert file_call.kwargs["retention"] == "1 day"

    def test_setup_logger_creates_directory(self, tmp_path):
        """测试自动创建日志目录。"""
        log_file = tmp_path / "logs" / "app.log"
        with patch.object(loguru_logger, "remove"):
            with patch.object(loguru_logger, "add"):
                setup_logger(log_file=str(log_file))
        assert log_file.parent.exists()


class TestGetLogger:
    """测试获取日志记录器。"""

    def test_get_logger_returns_logger(self):
        """测试返回 loguru logger 实例。"""
        logger = get_logger()
        assert logger is loguru_logger
