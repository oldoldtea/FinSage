"""文档加载与解析模块。

支持 PDF、TXT、Markdown 格式的财经文档导入和文本提取。
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from markdown import markdown

from utils.logger import get_logger
from utils.validators import sanitize_filename, validate_text_input

logger = get_logger()


class DocumentLoaderError(Exception):
    """文档加载异常。"""

    pass


class BaseDocumentLoader(ABC):
    """文档加载器抽象基类。"""

    @abstractmethod
    def load(self, file_path: str | Path) -> dict[str, Any]:
        """加载文档并提取内容。

        Args:
            file_path: 文件路径。

        Returns:
            包含文本内容和元数据的字典。
        """
        ...

    def _validate_path(self, file_path: str | Path) -> Path:
        """验证文件路径。

        Args:
            file_path: 文件路径。

        Returns:
            Path 对象。

        Raises:
            DocumentLoaderError: 当路径不合法时抛出。
        """
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoaderError(f"文件不存在: {path}")
        if not path.is_file():
            raise DocumentLoaderError(f"路径不是文件: {path}")
        return path


class PDFLoader(BaseDocumentLoader):
    """PDF 文档加载器。

    使用 PyMuPDF 提取 PDF 中的文本内容。
    """

    def load(self, file_path: str | Path) -> dict[str, Any]:
        """加载 PDF 文档。

        Args:
            file_path: PDF 文件路径。

        Returns:
            包含文本、页数和元数据的字典。
        """
        path = self._validate_path(file_path)

        try:
            doc = fitz.open(path)
            text_parts = []
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text_parts.append(page.get_text())

            full_text = "\n".join(text_parts)
            metadata = {
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", ""),
                "pages": len(doc),
            }
            doc.close()

            return {
                "source": str(path),
                "format": "pdf",
                "text": validate_text_input(full_text, max_length=1000000),
                "metadata": metadata,
            }
        except Exception as e:
            logger.error(f"PDF 加载失败 {path}: {e}")
            raise DocumentLoaderError(f"PDF 加载失败: {e}")


class TXTLoader(BaseDocumentLoader):
    """TXT 文本加载器。"""

    def load(self, file_path: str | Path) -> dict[str, Any]:
        """加载 TXT 文档。

        Args:
            file_path: TXT 文件路径。

        Returns:
            包含文本和元数据的字典。
        """
        path = self._validate_path(file_path)

        try:
            # 尝试多种编码
            encodings = ["utf-8", "gbk", "gb2312", "utf-16"]
            text = ""
            for encoding in encodings:
                try:
                    with open(path, "r", encoding=encoding) as f:
                        text = f.read()
                    break
                except UnicodeDecodeError:
                    continue

            if not text:
                raise DocumentLoaderError("无法解码文件内容，请检查编码格式")

            return {
                "source": str(path),
                "format": "txt",
                "text": validate_text_input(text, max_length=1000000),
                "metadata": {"encoding": encoding, "size": path.stat().st_size},
            }
        except Exception as e:
            logger.error(f"TXT 加载失败 {path}: {e}")
            raise DocumentLoaderError(f"TXT 加载失败: {e}")


class MarkdownLoader(BaseDocumentLoader):
    """Markdown 文档加载器。

    将 Markdown 转换为纯文本。
    """

    def load(self, file_path: str | Path) -> dict[str, Any]:
        """加载 Markdown 文档。

        Args:
            file_path: Markdown 文件路径。

        Returns:
            包含纯文本和元数据的字典。
        """
        path = self._validate_path(file_path)

        try:
            with open(path, "r", encoding="utf-8") as f:
                md_text = f.read()

            # Markdown 转 HTML 再去除标签得到纯文本
            html = markdown(md_text)
            # 简单去除 HTML 标签
            import re

            text = re.sub(r"<[^>]+>", "", html)
            text = re.sub(r"&\w+;", " ", text)

            return {
                "source": str(path),
                "format": "markdown",
                "text": validate_text_input(text, max_length=1000000),
                "raw_markdown": md_text,
                "metadata": {"size": path.stat().st_size},
            }
        except Exception as e:
            logger.error(f"Markdown 加载失败 {path}: {e}")
            raise DocumentLoaderError(f"Markdown 加载失败: {e}")


class DocumentLoader:
    """统一文档加载入口。

    根据文件扩展名自动选择对应的加载器。
    """

    _loaders: dict[str, type[BaseDocumentLoader]] = {
        ".pdf": PDFLoader,
        ".txt": TXTLoader,
        ".md": MarkdownLoader,
        ".markdown": MarkdownLoader,
    }

    @classmethod
    def _ensure_video_loader(cls) -> None:
        """懒加载视频加载器，避免循环导入。"""
        if ".mp4" not in cls._loaders:
            try:
                from data.video_loader import VideoLoader
                from data.video_processor import VideoProcessor

                for ext in VideoProcessor.SUPPORTED_FORMATS:
                    cls._loaders[ext] = VideoLoader
                logger.info("视频加载器已注册")
            except ImportError as e:
                logger.warning(f"视频加载器不可用: {e}")

    @classmethod
    def load(cls, file_path: str | Path) -> dict[str, Any]:
        """加载文档。

        Args:
            file_path: 文件路径。

        Returns:
            文档内容字典。

        Raises:
            DocumentLoaderError: 当格式不支持或加载失败时抛出。
        """
        cls._ensure_video_loader()

        path = Path(file_path)
        ext = path.suffix.lower()

        loader_cls = cls._loaders.get(ext)
        if not loader_cls:
            supported = ", ".join(cls._loaders.keys())
            raise DocumentLoaderError(f"不支持的文件格式: {ext}（支持: {supported}）")

        loader = loader_cls()
        return loader.load(path)

    @classmethod
    def register_loader(cls, extension: str, loader: type[BaseDocumentLoader]) -> None:
        """注册自定义加载器。

        Args:
            extension: 文件扩展名（含点号）。
            loader: 加载器类。
        """
        cls._loaders[extension.lower()] = loader
        logger.info(f"已注册文档加载器: {extension} -> {loader.__name__}")

    @classmethod
    def get_supported_formats(cls) -> list[str]:
        """获取所有支持的文件格式。

        Returns:
            扩展名列表。
        """
        cls._ensure_video_loader()
        return list(cls._loaders.keys())
