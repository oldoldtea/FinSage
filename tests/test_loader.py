"""文档加载与解析单元测试。"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from data.loader import (
    BaseDocumentLoader,
    DocumentLoader,
    DocumentLoaderError,
    MarkdownLoader,
    PDFLoader,
    TXTLoader,
)


class TestDocumentLoaderError:
    def test_exception_inheritance(self):
        assert issubclass(DocumentLoaderError, Exception)


class TestBaseDocumentLoader:
    def test_validate_path_success(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello")
        loader = TXTLoader()
        path = loader._validate_path(f)
        assert path == f

    def test_validate_path_not_exists(self, tmp_path):
        loader = TXTLoader()
        with pytest.raises(DocumentLoaderError, match="文件不存在"):
            loader._validate_path(tmp_path / "no.txt")

    def test_validate_path_not_file(self, tmp_path):
        loader = TXTLoader()
        with pytest.raises(DocumentLoaderError, match="路径不是文件"):
            loader._validate_path(tmp_path)


class TestTXTLoader:
    def test_load_utf8(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("UTF-8 内容", encoding="utf-8")
        result = TXTLoader().load(f)
        assert result["format"] == "txt"
        assert "UTF-8 内容" in result["text"]
        assert result["metadata"]["encoding"] == "utf-8"

    def test_load_gbk(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("GBK 内容", encoding="gbk")
        result = TXTLoader().load(f)
        assert "GBK 内容" in result["text"]

    def test_load_utf16(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("UTF16 内容", encoding="utf-16")
        result = TXTLoader().load(f)
        assert "UTF16 内容" in result["text"]

    def test_load_all_encodings_fail(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_bytes(b"\xff\xfe\x00\x00\x00")
        with pytest.raises(DocumentLoaderError, match="无法解码"):
            TXTLoader().load(f)


class TestMarkdownLoader:
    def test_load_md(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("# 标题\n\n正文内容。", encoding="utf-8")
        result = MarkdownLoader().load(f)
        assert result["format"] == "markdown"
        assert "标题" in result["text"]
        assert "正文内容" in result["text"]
        assert "# 标题" in result["raw_markdown"]

    def test_load_html_tags_stripped(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("<script>alert(1)</script>", encoding="utf-8")
        result = MarkdownLoader().load(f)
        assert "<script>" not in result["text"]


class TestPDFLoader:
    @patch("data.loader.fitz.open")
    def test_load_pdf(self, mock_open, tmp_path):
        doc = MagicMock()
        doc.metadata = {"title": "Test", "author": "A", "subject": "S"}
        doc.__len__ = MagicMock(return_value=2)
        page = MagicMock()
        page.get_text.return_value = "Page text"
        doc.load_page.return_value = page
        mock_open.return_value = doc

        f = tmp_path / "test.pdf"
        f.write_text("dummy")
        result = PDFLoader().load(f)
        assert result["format"] == "pdf"
        assert "Page text" in result["text"]
        assert result["metadata"]["pages"] == 2
        doc.close.assert_called_once()

    @patch("data.loader.fitz.open")
    def test_load_pdf_error(self, mock_open, tmp_path):
        mock_open.side_effect = Exception("corrupt")
        f = tmp_path / "test.pdf"
        f.write_text("dummy")
        with pytest.raises(DocumentLoaderError, match="PDF 加载失败"):
            PDFLoader().load(f)


class TestDocumentLoader:
    def test_load_txt(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello world", encoding="utf-8")
        result = DocumentLoader.load(f)
        assert result["format"] == "txt"

    def test_load_md(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("# MD", encoding="utf-8")
        result = DocumentLoader.load(f)
        assert result["format"] == "markdown"

    def test_load_unsupported(self, tmp_path):
        f = tmp_path / "test.xyz"
        f.write_text("hello", encoding="utf-8")
        with pytest.raises(DocumentLoaderError, match="不支持的文件格式"):
            DocumentLoader.load(f)

    def test_register_loader(self):
        class DummyLoader(BaseDocumentLoader):
            def load(self, path):
                return {"text": "dummy"}
        DocumentLoader.register_loader(".xyz", DummyLoader)
        assert ".xyz" in DocumentLoader._loaders

    def test_get_supported_formats(self):
        formats = DocumentLoader.get_supported_formats()
        assert ".txt" in formats
        assert ".pdf" in formats
        assert ".md" in formats

    def test_ensure_video_loader(self):
        from unittest.mock import patch
        with patch("data.video_processor.VideoProcessor") as mock_vp:
            with patch("data.video_loader.VideoLoader") as mock_vl:
                mock_vp.SUPPORTED_FORMATS = [".mp4", ".avi"]
                DocumentLoader._loaders.pop(".mp4", None)
                DocumentLoader._ensure_video_loader()
                assert ".mp4" in DocumentLoader._loaders
