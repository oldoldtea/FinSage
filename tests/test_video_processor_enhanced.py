"""视频处理器增强功能单元测试。"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from data.video_processor import VideoProcessor


class TestVideoProcessorEnhanced:
    """测试视频处理器进度控制和关键帧配额管理。"""

    def test_progress_callback(self):
        """测试进度回调。"""
        processor = VideoProcessor()
        progress_calls = []

        def callback(current, total):
            progress_calls.append((current, total))

        # Mock cv2.VideoCapture
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            5: 30.0,   # CAP_PROP_FPS
            7: 90,     # CAP_PROP_FRAME_COUNT
        }.get(prop, 0)

        # 模拟读取 90 帧
        frames = []
        for i in range(90):
            frame = MagicMock()
            frames.append((True, frame))
        frames.append((False, None))  # 结束

        mock_cap.read.side_effect = frames

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            with patch("cv2.VideoCapture", return_value=mock_cap):
                with patch("cv2.imwrite"):
                    result = processor.extract_keyframes(
                        tmp_path,
                        interval_sec=1,
                        progress_callback=callback,
                    )

            # 应该有进度回调（每30帧一次）
            assert len(progress_calls) > 0
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_enforce_keyframe_quota(self):
        """测试关键帧配额管理。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = VideoProcessor(keyframes_dir=tmpdir)

            # 创建模拟关键帧文件
            for i in range(10):
                f = Path(tmpdir) / f"video_{i:03d}.0s.jpg"
                f.write_text("dummy")
                # 修改时间递增，使文件有先后顺序
                import os
                import time
                os.utime(f, (time.time() + i, time.time() + i))

            # 限制为 5 个文件
            deleted = processor.enforce_keyframe_quota(max_files=5)

            # 应删除到 80% = 4 个
            remaining = list(Path(tmpdir).glob("*.jpg"))
            assert len(remaining) == 4

    def test_enforce_keyframe_quota_by_size(self):
        """测试按大小配额管理。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            processor = VideoProcessor(keyframes_dir=tmpdir)

            # 创建大文件（每个 1MB）
            for i in range(10):
                f = Path(tmpdir) / f"video_{i:03d}.0s.jpg"
                f.write_bytes(b"x" * (1024 * 1024))
                import os
                import time
                os.utime(f, (time.time() + i, time.time() + i))

            # 限制为 3MB（应删除使总大小降到 2.4MB 以下的文件）
            deleted = processor.enforce_keyframe_quota(
                max_files=1000, max_size_mb=3
            )

            assert deleted > 0
            remaining = list(Path(tmpdir).glob("*.jpg"))
            total_size = sum(r.stat().st_size for r in remaining)
            assert total_size <= 3 * 0.8 * 1024 * 1024
