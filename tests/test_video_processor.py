"""视频处理模块单元测试。"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from data.video_processor import VideoProcessor, VideoProcessorError


class TestVideoProcessor:
    """测试视频处理器。"""

    @pytest.fixture
    def processor(self):
        """提供视频处理器实例（使用 tiny 模型加速测试）。"""
        return VideoProcessor(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )

    @pytest.fixture
    def sample_video(self):
        """创建测试用的临时视频文件。"""
        # 使用 ffmpeg 生成一个 3 秒的测试视频
        temp_dir = tempfile.mkdtemp()
        video_path = Path(temp_dir) / "test_video.mp4"

        # 生成 3 秒 1280x720 测试视频 + 音频
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", "testsrc=duration=3:size=1280x720:rate=30",
            "-f", "lavfi",
            "-i", "sine=frequency=1000:duration=3",
            "-pix_fmt", "yuv420p",
            "-y",
            str(video_path),
        ]
        os.system(" ".join(cmd) + " > /dev/null 2>&1")

        yield video_path

        # 清理
        if video_path.exists():
            video_path.unlink()
        if Path(temp_dir).exists():
            Path(temp_dir).rmdir()

    def test_init(self, processor):
        """测试初始化。"""
        assert processor.whisper_model_size == "tiny"
        assert processor.whisper_device == "cpu"
        assert processor.keyframe_interval == 5
        assert processor._whisper_model is None

    def test_validate_video_not_found(self, processor):
        """测试验证不存在的视频。"""
        with pytest.raises(VideoProcessorError, match="不存在"):
            processor._validate_video("/nonexistent/video.mp4")

    def test_validate_video_unsupported_format(self, processor, tmp_path):
        """测试验证不支持的格式。"""
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("fake")
        with pytest.raises(VideoProcessorError, match="不支持"):
            processor._validate_video(bad_file)

    def test_get_video_info(self, processor, sample_video):
        """测试获取视频信息。"""
        if not sample_video.exists():
            pytest.skip("测试视频未生成")

        info = processor._get_video_info(sample_video)
        assert info["width"] == 1280
        assert info["height"] == 720
        assert info["duration"] >= 2.5  # 约 3 秒
        assert info["has_audio"] is True
        assert info["fps"] > 0

    def test_extract_audio(self, processor, sample_video):
        """测试音频提取。"""
        if not sample_video.exists():
            pytest.skip("测试视频未生成")

        audio_path = processor.extract_audio(sample_video)
        assert Path(audio_path).exists()
        assert Path(audio_path).suffix == ".wav"

        # 清理
        Path(audio_path).unlink(missing_ok=True)

    def test_extract_keyframes(self, processor, sample_video):
        """测试关键帧提取。"""
        if not sample_video.exists():
            pytest.skip("测试视频未生成")

        with tempfile.TemporaryDirectory() as tmpdir:
            keyframes = processor.extract_keyframes(
                sample_video,
                interval_sec=1,
                output_dir=tmpdir,
            )

            # 3 秒视频，1 秒间隔，应该提取约 3-4 帧
            assert len(keyframes) >= 2
            assert all("timestamp" in kf for kf in keyframes)
            assert all("frame_path" in kf for kf in keyframes)
            assert all(Path(kf["frame_path"]).exists() for kf in keyframes)

    def test_describe_keyframes(self, processor):
        """测试关键帧描述（预留接口）。"""
        keyframes = [
            {"timestamp": 0.0, "frame_path": "/tmp/test.jpg", "description": ""},
            {"timestamp": 5.0, "frame_path": "/tmp/test2.jpg", "description": ""},
        ]

        result = processor.describe_keyframes(keyframes)
        assert len(result) == 2
        assert "[关键帧 1]" in result[0]["description"]
        assert "0.0s" in result[0]["description"]

    def test_srt_time_to_seconds(self, processor):
        """测试 SRT 时间解析。"""
        assert processor._srt_time_to_seconds("00:01:23,456") == 83.456
        assert processor._srt_time_to_seconds("00:00:05,000") == 5.0
        assert processor._srt_time_to_seconds("01:00:00,000") == 3600.0

    def test_parse_srt(self, processor, tmp_path):
        """测试 SRT 字幕解析。"""
        srt_content = """1
00:00:01,000 --> 00:00:05,000
Hello world

2
00:00:06,000 --> 00:00:10,000
Second line
"""
        srt_file = tmp_path / "test.srt"
        srt_file.write_text(srt_content, encoding="utf-8")

        subtitles = processor._parse_srt(srt_file)
        assert len(subtitles) == 2
        assert subtitles[0]["text"] == "Hello world"
        assert subtitles[0]["start"] == 1.0
        assert subtitles[0]["end"] == 5.0
        assert subtitles[0]["source"] == "subtitle"

    def test_process_mock(self, processor, tmp_path):
        """测试完整处理流程（Mock 方式）。"""
        video_path = tmp_path / "mock.mp4"
        video_path.write_text("fake video content")

        # Mock 验证通过
        with patch.object(processor, "_validate_video", return_value=video_path):
            with patch.object(
                processor,
                "_get_video_info",
                return_value={
                    "duration": 10.0,
                    "width": 1920,
                    "height": 1080,
                    "fps": 30.0,
                    "has_audio": True,
                    "has_subtitle": False,
                },
            ):
                with patch.object(
                    processor,
                    "extract_subtitles",
                    return_value=[],
                ):
                    with patch.object(
                        processor,
                        "extract_audio",
                        return_value=str(tmp_path / "audio.wav"),
                    ):
                        with patch.object(
                            processor,
                            "transcribe_audio",
                            return_value=[
                                {
                                    "start": 0.0,
                                    "end": 5.0,
                                    "text": "测试文本",
                                    "confidence": 0.95,
                                    "source": "asr",
                                }
                            ],
                        ):
                            with patch.object(
                                processor,
                                "extract_keyframes",
                                return_value=[
                                    {
                                        "timestamp": 0.0,
                                        "frame_path": "/tmp/frame.jpg",
                                        "description": "",
                                    }
                                ],
                            ):
                                result = processor.process(video_path)

        assert result["format"] == "video"
        assert result["text"] == "测试文本"
        assert len(result["segments"]) == 1
        assert len(result["keyframes"]) == 1
        assert result["metadata"]["duration"] == 10.0

    def test_cleanup_keyframes(self, processor, tmp_path):
        """测试关键帧清理。"""
        processor.keyframes_dir = tmp_path

        # 创建测试关键帧文件
        (tmp_path / "testvideo_0000.0s.jpg").write_text("fake")
        (tmp_path / "testvideo_0005.0s.jpg").write_text("fake")
        (tmp_path / "othervideo_0000.0s.jpg").write_text("fake")

        processor.cleanup_keyframes("testvideo")

        assert not (tmp_path / "testvideo_0000.0s.jpg").exists()
        assert not (tmp_path / "testvideo_0005.0s.jpg").exists()
        assert (tmp_path / "othervideo_0000.0s.jpg").exists()


class TestVideoLoader:
    """测试视频加载器。"""

    def test_load_mock(self):
        """测试视频加载（Mock 方式）。"""
        from data.video_loader import VideoLoader

        mock_processor = MagicMock()
        mock_processor.process.return_value = {
            "source": "/tmp/test.mp4",
            "format": "video",
            "text": "测试文本内容",
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "片段1", "source": "asr"}
            ],
            "keyframes": [
                {"timestamp": 0.0, "frame_path": "/tmp/frame.jpg", "description": ""}
            ],
            "metadata": {"duration": 10.0},
        }

        loader = VideoLoader(processor=mock_processor)

        with patch.object(loader, "_validate_path", return_value=Path("/tmp/test.mp4")):
            result = loader.load("/tmp/test.mp4")

        assert result["format"] == "video"
        assert result["text"] == "测试文本内容"
        assert len(result["segments"]) == 1
        assert len(result["keyframes"]) == 1
        assert result["metadata"]["loader"] == "VideoLoader"
        mock_processor.process.assert_called_once()
