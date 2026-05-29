"""视频处理模块。

支持从视频文件中提取音频、ASR 转录、字幕提取、关键帧提取，
并将处理结果合并为结构化文档。

依赖:
    - ffmpeg (系统命令)
    - faster-whisper (ASR)
    - opencv-python (关键帧提取)
    - ffmpeg-python (音频提取)
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import ffmpeg
from faster_whisper import WhisperModel

from utils.logger import get_logger
from utils.validators import sanitize_filename

logger = get_logger()


class VideoProcessorError(Exception):
    """视频处理异常。"""

    pass


class VideoProcessor:
    """视频处理器。

    提供视频的音频提取、ASR 转录、字幕提取、关键帧提取和完整处理管道。
    """

    # 支持的视频格式
    SUPPORTED_FORMATS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}

    # 字幕编码尝试列表
    SUBTITLE_ENCODINGS = ["utf-8", "gbk", "gb2312", "utf-16", "latin-1"]

    def __init__(
        self,
        whisper_model_size: str = "base",
        whisper_device: str = "cpu",
        whisper_compute_type: str = "int8",
        temp_dir: str | None = None,
        keyframes_dir: str = "./keyframes",
        keyframe_interval: int = 5,
    ) -> None:
        """初始化视频处理器。

        Args:
            whisper_model_size: Whisper 模型大小 (tiny/base/small/medium/large)。
            whisper_device: 运行设备 (cpu/cuda)。
            whisper_compute_type: 计算类型 (int8/int8_float16/float16/float32)。
            temp_dir: 临时文件目录，为 None 时使用系统临时目录。
            keyframes_dir: 关键帧存储目录。
            keyframe_interval: 关键帧提取间隔（秒）。
        """
        self.whisper_model_size = whisper_model_size
        self.whisper_device = whisper_device
        self.whisper_compute_type = whisper_compute_type
        self.temp_dir = temp_dir or tempfile.gettempdir()
        self.keyframes_dir = Path(keyframes_dir)
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self.keyframe_interval = keyframe_interval

        self._whisper_model: WhisperModel | None = None

        logger.info(
            f"VideoProcessor 初始化: model={whisper_model_size}, "
            f"device={whisper_device}, compute_type={whisper_compute_type}"
        )

    def _get_whisper_model(self) -> WhisperModel:
        """懒加载 Whisper 模型。"""
        if self._whisper_model is None:
            logger.info(f"正在加载 Whisper 模型: {self.whisper_model_size}")
            self._whisper_model = WhisperModel(
                self.whisper_model_size,
                device=self.whisper_device,
                compute_type=self.whisper_compute_type,
            )
            logger.info("Whisper 模型加载完成")
        return self._whisper_model

    def _validate_video(self, video_path: str | Path) -> Path:
        """验证视频文件。

        Args:
            video_path: 视频文件路径。

        Returns:
            Path 对象。

        Raises:
            VideoProcessorError: 当文件不合法时抛出。
        """
        path = Path(video_path)
        if not path.exists():
            raise VideoProcessorError(f"视频文件不存在: {path}")
        if not path.is_file():
            raise VideoProcessorError(f"路径不是文件: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_FORMATS:
            supported = ", ".join(self.SUPPORTED_FORMATS)
            raise VideoProcessorError(f"不支持的格式: {ext}（支持: {supported}）")

        return path

    def _get_video_info(self, video_path: str | Path) -> dict[str, Any]:
        """获取视频元信息。

        Args:
            video_path: 视频文件路径。

        Returns:
            包含时长、分辨率、帧率等信息的字典。
        """
        try:
            probe = ffmpeg.probe(str(video_path))
            video_stream = next(
                (s for s in probe["streams"] if s["codec_type"] == "video"), None
            )
            audio_stream = next(
                (s for s in probe["streams"] if s["codec_type"] == "audio"), None
            )

            info = {
                "duration": float(probe["format"].get("duration", 0)),
                "width": int(video_stream.get("width", 0)) if video_stream else 0,
                "height": int(video_stream.get("height", 0)) if video_stream else 0,
                "fps": 0.0,
                "has_audio": audio_stream is not None,
                "has_subtitle": any(
                    s["codec_type"] == "subtitle" for s in probe["streams"]
                ),
            }

            if video_stream and "r_frame_rate" in video_stream:
                num, den = video_stream["r_frame_rate"].split("/")
                info["fps"] = float(num) / float(den) if float(den) != 0 else 0.0

            return info
        except Exception as e:
            logger.warning(f"获取视频信息失败: {e}")
            return {
                "duration": 0,
                "width": 0,
                "height": 0,
                "fps": 0.0,
                "has_audio": False,
                "has_subtitle": False,
            }

    def extract_audio(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        sample_rate: int = 16000,
    ) -> str:
        """从视频中提取音频。

        Args:
            video_path: 视频文件路径。
            output_path: 输出音频路径，为 None 时自动生成。
            sample_rate: 输出采样率（Hz）。

        Returns:
            输出音频文件路径。

        Raises:
            VideoProcessorError: 当提取失败时抛出。
        """
        video_path = self._validate_video(video_path)

        if output_path is None:
            output_path = Path(self.temp_dir) / f"{video_path.stem}_audio.wav"
        else:
            output_path = Path(output_path)

        try:
            logger.info(f"提取音频: {video_path} -> {output_path}")
            (
                ffmpeg
                .input(str(video_path))
                .output(
                    str(output_path),
                    vn=None,  # 无视频
                    acodec="pcm_s16le",  # 16-bit PCM
                    ac=1,  # 单声道
                    ar=sample_rate,  # 采样率
                )
                .overwrite_output()
                .run(quiet=True)
            )
            logger.info(f"音频提取完成: {output_path}")
            return str(output_path)
        except ffmpeg.Error as e:
            stderr = e.stderr.decode("utf-8", errors="ignore") if e.stderr else ""
            logger.error(f"音频提取失败: {stderr}")
            raise VideoProcessorError(f"音频提取失败: {stderr}")
        except Exception as e:
            logger.error(f"音频提取失败: {e}")
            raise VideoProcessorError(f"音频提取失败: {e}")

    def transcribe_audio(
        self,
        audio_path: str | Path,
        language: str = "zh",
        vad_filter: bool = True,
    ) -> list[dict[str, Any]]:
        """使用 faster-whisper 转录音频。

        Args:
            audio_path: 音频文件路径。
            language: 语言代码（zh/en/ja 等）。
            vad_filter: 是否启用 VAD 过滤静音。

        Returns:
            转录片段列表，每条包含 start/end/text/confidence。
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise VideoProcessorError(f"音频文件不存在: {audio_path}")

        try:
            logger.info(f"开始 ASR 转录: {audio_path}")
            model = self._get_whisper_model()
            segments, info = model.transcribe(
                str(audio_path),
                language=language,
                vad_filter=vad_filter,
                vad_parameters={"min_silence_duration_ms": 500},
            )

            results = []
            for segment in segments:
                results.append(
                    {
                        "start": round(segment.start, 2),
                        "end": round(segment.end, 2),
                        "text": segment.text.strip(),
                        "confidence": round(getattr(segment, "avg_logprob", 0.0), 4),
                        "source": "asr",
                    }
                )

            logger.info(f"ASR 转录完成: {len(results)} 个片段")
            return results
        except Exception as e:
            logger.error(f"ASR 转录失败: {e}")
            raise VideoProcessorError(f"ASR 转录失败: {e}")

    def extract_subtitles(self, video_path: str | Path) -> list[dict[str, Any]]:
        """提取视频内嵌字幕。

        优先提取字幕流，无字幕时返回空列表。

        Args:
            video_path: 视频文件路径。

        Returns:
            字幕片段列表，每条包含 start/end/text/source="subtitle"。
        """
        video_path = self._validate_video(video_path)

        try:
            probe = ffmpeg.probe(str(video_path))
            subtitle_streams = [
                s for s in probe["streams"] if s["codec_type"] == "subtitle"
            ]

            if not subtitle_streams:
                logger.info(f"视频无内嵌字幕: {video_path}")
                return []

            logger.info(f"发现 {len(subtitle_streams)} 个字幕流")
            all_subtitles = []

            for idx, stream in enumerate(subtitle_streams):
                subtitle_path = (
                    Path(self.temp_dir) / f"{video_path.stem}_subtitle_{idx}.srt"
                )
                try:
                    (
                        ffmpeg
                        .input(str(video_path))
                        .output(str(subtitle_path), map=f"0:s:{idx}")
                        .overwrite_output()
                        .run(quiet=True)
                    )

                    subtitles = self._parse_srt(subtitle_path)
                    all_subtitles.extend(subtitles)

                    # 清理临时字幕文件
                    subtitle_path.unlink(missing_ok=True)
                except Exception as e:
                    logger.warning(f"提取字幕流 {idx} 失败: {e}")
                    continue

            logger.info(f"字幕提取完成: {len(all_subtitles)} 条")
            return all_subtitles

        except Exception as e:
            logger.warning(f"字幕提取失败: {e}")
            return []

    def _parse_srt(self, srt_path: Path) -> list[dict[str, Any]]:
        """解析 SRT 字幕文件。

        Args:
            srt_path: SRT 文件路径。

        Returns:
            字幕片段列表。
        """
        content = self._read_with_encodings(srt_path)
        if not content:
            return []

        # SRT 格式: 序号\n时间码 --> 时间码\n文本\n\n
        pattern = re.compile(
            r"\d+\s+"
            r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s+-->\s+"
            r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s+"
            r"(.+?)(?=\n\n|\Z)",
            re.DOTALL,
        )

        results = []
        for match in pattern.finditer(content):
            start = self._srt_time_to_seconds(match.group(1))
            end = self._srt_time_to_seconds(match.group(2))
            text = match.group(3).replace("\n", " ").strip()

            if text:
                results.append(
                    {
                        "start": round(start, 2),
                        "end": round(end, 2),
                        "text": text,
                        "source": "subtitle",
                    }
                )

        return results

    def _read_with_encodings(self, file_path: Path) -> str:
        """尝试多种编码读取文件。

        Args:
            file_path: 文件路径。

        Returns:
            文件内容，全部失败返回空字符串。
        """
        for encoding in self.SUBTITLE_ENCODINGS:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    return f.read()
            except (UnicodeDecodeError, UnicodeError):
                continue
        logger.warning(f"无法解码文件: {file_path}")
        return ""

    @staticmethod
    def _srt_time_to_seconds(time_str: str) -> float:
        """将 SRT 时间码转为秒数。

        Args:
            time_str: 如 "00:01:23,456" 或 "00:01:23.456"。

        Returns:
            秒数。
        """
        time_str = time_str.replace(",", ".")
        parts = time_str.split(":")
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
        return hours * 3600 + minutes * 60 + seconds

    def extract_keyframes(
        self,
        video_path: str | Path,
        interval_sec: int | None = None,
        output_dir: str | Path | None = None,
        progress_callback: Any | None = None,
    ) -> list[dict[str, Any]]:
        """提取视频关键帧。

        Args:
            video_path: 视频文件路径。
            interval_sec: 提取间隔（秒），为 None 时使用默认值。
            output_dir: 输出目录，为 None 时使用默认 keyframes 目录。
            progress_callback: 进度回调函数，参数为 (current_frame, total_frames)。

        Returns:
            关键帧列表，每条包含 timestamp/frame_path。
        """
        video_path = self._validate_video(video_path)
        interval = interval_sec or self.keyframe_interval
        output_dir = Path(output_dir) if output_dir else self.keyframes_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VideoProcessorError(f"无法打开视频: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        frame_interval = int(fps * interval)
        if frame_interval <= 0:
            frame_interval = 1

        keyframes = []
        frame_count = 0
        saved_count = 0

        safe_name = sanitize_filename(video_path.stem)

        logger.info(f"提取关键帧: {video_path}, 间隔={interval}秒, fps={fps:.1f}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                timestamp = round(frame_count / fps, 2) if fps > 0 else 0.0
                frame_filename = f"{safe_name}_{timestamp:06.1f}s.jpg"
                frame_path = output_dir / frame_filename

                cv2.imwrite(str(frame_path), frame)

                keyframes.append(
                    {
                        "timestamp": timestamp,
                        "frame_path": str(frame_path),
                        "description": "",  # 预留：后续接入多模态模型
                    }
                )
                saved_count += 1

            frame_count += 1

            # 进度回调
            if progress_callback and total_frames > 0 and frame_count % 30 == 0:
                progress_callback(frame_count, total_frames)

        cap.release()
        logger.info(f"关键帧提取完成: {saved_count} 帧")
        return keyframes

    def describe_keyframes(
        self,
        keyframes: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """描述关键帧内容（预留接口）。

        当前返回占位描述，后续可接入 Qwen-VL / GPT-4V 等多模态模型。

        Args:
            keyframes: 关键帧列表。

        Returns:
            带描述的关键帧列表。
        """
        for i, kf in enumerate(keyframes):
            # 预留：接入多模态模型进行图像理解
            kf["description"] = f"[关键帧 {i+1}] 时间戳 {kf['timestamp']}s"

        return keyframes

    def process(
        self,
        video_path: str | Path,
        extract_audio_flag: bool = True,
        transcribe_flag: bool = True,
        extract_subtitle_flag: bool = True,
        extract_keyframe_flag: bool = True,
        language: str = "zh",
    ) -> dict[str, Any]:
        """执行完整的视频处理管道。

        处理流程：
        1. 获取视频元信息
        2. 优先提取字幕（如有）
        3. 无字幕时提取音频并 ASR 转录
        4. 提取关键帧
        5. 合并为结构化文档

        Args:
            video_path: 视频文件路径。
            extract_audio_flag: 是否提取音频。
            transcribe_flag: 是否执行 ASR。
            extract_subtitle_flag: 是否提取字幕。
            extract_keyframe_flag: 是否提取关键帧。
            language: ASR 语言。

        Returns:
            结构化处理结果字典。
        """
        video_path = self._validate_video(video_path)
        video_info = self._get_video_info(video_path)

        result = {
            "source": str(video_path),
            "format": "video",
            "text": "",
            "segments": [],
            "keyframes": [],
            "metadata": {
                **video_info,
                "filename": video_path.name,
                "processed_at": self._get_timestamp(),
            },
        }

        temp_audio_path: str | None = None

        try:
            # Step 1: 字幕提取（优先）
            if extract_subtitle_flag and video_info.get("has_subtitle"):
                subtitles = self.extract_subtitles(video_path)
                if subtitles:
                    result["segments"] = subtitles
                    result["text"] = "\n".join(s["text"] for s in subtitles)
                    logger.info(f"使用字幕作为文本来源: {len(subtitles)} 条")

            # Step 2: 无字幕时，提取音频 + ASR
            if not result["text"] and extract_audio_flag and transcribe_flag:
                if video_info.get("has_audio"):
                    temp_audio_path = self.extract_audio(video_path)
                    result["metadata"]["audio_sample_rate"] = 16000

                    transcriptions = self.transcribe_audio(
                        temp_audio_path, language=language
                    )
                    result["segments"] = transcriptions
                    result["text"] = "\n".join(s["text"] for s in transcriptions)
                    logger.info(f"使用 ASR 作为文本来源: {len(transcriptions)} 个片段")
                else:
                    logger.warning("视频无音频轨道，跳过 ASR")

            # Step 3: 关键帧提取
            if extract_keyframe_flag:
                keyframes = self.extract_keyframes(video_path)
                keyframes = self.describe_keyframes(keyframes)
                result["keyframes"] = keyframes

        finally:
            # 清理临时音频文件
            if temp_audio_path and Path(temp_audio_path).exists():
                Path(temp_audio_path).unlink(missing_ok=True)
                logger.debug(f"清理临时音频: {temp_audio_path}")

        return result

    @staticmethod
    def _get_timestamp() -> str:
        """获取当前时间戳字符串。"""
        from datetime import datetime

        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def cleanup_keyframes(self, video_name: str | None = None) -> None:
        """清理关键帧文件。

        Args:
            video_name: 视频文件名（不含扩展名），为 None 时清理全部。
        """
        if video_name:
            safe_name = sanitize_filename(video_name)
            for f in self.keyframes_dir.glob(f"{safe_name}_*.jpg"):
                f.unlink(missing_ok=True)
            logger.info(f"清理关键帧: {safe_name}")
        else:
            for f in self.keyframes_dir.glob("*.jpg"):
                f.unlink(missing_ok=True)
            logger.info("清理全部关键帧")

    def enforce_keyframe_quota(
        self,
        max_files: int = 1000,
        max_size_mb: int = 500,
    ) -> int:
        """强制关键帧配额管理（LRU 清理）。

        当关键帧数量或总大小超过配额时，删除最旧的关键帧。

        Args:
            max_files: 最大文件数。
            max_size_mb: 最大总大小（MB）。

        Returns:
            删除的文件数。
        """
        keyframe_files = list(self.keyframes_dir.glob("*.jpg"))
        if not keyframe_files:
            return 0

        # 按修改时间排序（最旧的在前）
        keyframe_files.sort(key=lambda f: f.stat().st_mtime)

        total_size = sum(f.stat().st_size for f in keyframe_files)
        total_size_mb = total_size / (1024 * 1024)

        to_delete = 0
        target_files = int(max_files * 0.8)
        target_size = int(max_size_mb * 0.8 * 1024 * 1024)

        # 检查是否需要清理
        while len(keyframe_files) - to_delete > target_files or (
            total_size > target_size and to_delete < len(keyframe_files)
        ):
            to_delete += 1

        if to_delete == 0:
            return 0

        # 删除最旧的文件
        deleted = 0
        for i in range(to_delete):
            try:
                keyframe_files[i].unlink()
                deleted += 1
            except Exception:
                pass

        logger.info(
            f"关键帧 LRU 清理: {deleted} 个文件 "
            f"(剩余 {len(keyframe_files) - deleted} 个)"
        )
        return deleted
