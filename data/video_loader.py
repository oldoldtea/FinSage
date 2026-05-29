"""视频文档加载器模块。

将视频文件转换为标准文档格式，支持通过 DocumentLoader 统一入口加载。
"""

from pathlib import Path
from typing import Any

from data.loader import BaseDocumentLoader, DocumentLoaderError
from data.video_processor import VideoProcessor, VideoProcessorError
from utils.logger import get_logger
from utils.validators import validate_text_input

logger = get_logger()


class VideoLoader(BaseDocumentLoader):
    """视频文档加载器。

    使用 VideoProcessor 处理视频文件，返回标准文档格式。
    """

    def __init__(
        self,
        processor: VideoProcessor | None = None,
        extract_audio: bool = True,
        transcribe: bool = True,
        extract_subtitle: bool = True,
        extract_keyframe: bool = True,
        language: str = "zh",
    ) -> None:
        """初始化视频加载器。

        Args:
            processor: VideoProcessor 实例，为 None 时自动创建。
            extract_audio: 是否提取音频。
            transcribe: 是否执行 ASR 转录。
            extract_subtitle: 是否提取字幕。
            extract_keyframe: 是否提取关键帧。
            language: ASR 语言。
        """
        self.processor = processor or VideoProcessor()
        self.extract_audio = extract_audio
        self.transcribe = transcribe
        self.extract_subtitle = extract_subtitle
        self.extract_keyframe = extract_keyframe
        self.language = language

    def load(self, file_path: str | Path) -> dict[str, Any]:
        """加载视频文件并转换为文档格式。

        Args:
            file_path: 视频文件路径。

        Returns:
            标准文档格式字典，包含 text、segments、keyframes、metadata。

        Raises:
            DocumentLoaderError: 当加载失败时抛出。
        """
        path = self._validate_path(file_path)

        try:
            logger.info(f"加载视频文档: {path}")
            result = self.processor.process(
                video_path=path,
                extract_audio_flag=self.extract_audio,
                transcribe_flag=self.transcribe,
                extract_subtitle_flag=self.extract_subtitle,
                extract_keyframe_flag=self.extract_keyframe,
                language=self.language,
            )

            # 标准化为文档格式
            doc = {
                "source": result["source"],
                "format": "video",
                "text": validate_text_input(result.get("text", ""), max_length=1000000),
                "segments": result.get("segments", []),
                "keyframes": result.get("keyframes", []),
                "metadata": {
                    **result.get("metadata", {}),
                    "loader": "VideoLoader",
                },
            }

            logger.info(
                f"视频加载完成: {path.name}, "
                f"文本={len(doc['text'])}字符, "
                f"片段={len(doc['segments'])}, "
                f"关键帧={len(doc['keyframes'])}"
            )
            return doc

        except VideoProcessorError as e:
            logger.error(f"视频处理失败 {path}: {e}")
            raise DocumentLoaderError(f"视频处理失败: {e}")
        except Exception as e:
            logger.error(f"视频加载失败 {path}: {e}")
            raise DocumentLoaderError(f"视频加载失败: {e}")
