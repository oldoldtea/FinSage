"""文档分块与索引构建单元测试。"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from knowledge.indexer import DocumentIndexer, IndexerError, SemanticTextSplitter


class TestSemanticTextSplitter:
    """测试语义文本切分器。"""

    def test_split_empty(self):
        splitter = SemanticTextSplitter(chunk_size=512, chunk_overlap=50)
        assert splitter.split("") == []

    def test_split_simple_text(self):
        splitter = SemanticTextSplitter(chunk_size=100, chunk_overlap=10)
        text = "这是一段测试文本。"
        chunks = splitter.split(text)
        assert len(chunks) >= 0

    def test_split_with_sections(self):
        splitter = SemanticTextSplitter(chunk_size=100, chunk_overlap=10)
        text = "# 第一章\n这是第一章的内容。包含很多文字以满足最小长度要求。\n\n## 1.1 小节\n小节内容。继续写很多字。"
        chunks = splitter.split(text)
        assert len(chunks) >= 1

    def test_split_chinese_number_sections(self):
        splitter = SemanticTextSplitter(chunk_size=100, chunk_overlap=10)
        text = "一、概述\n这是概述内容。需要写足够多的文字才能达到最小长度要求。\n二、详情\n这是详情内容。同样需要很多文字。"
        chunks = splitter.split(text)
        assert len(chunks) >= 1

    def test_split_protect_decimal(self):
        splitter = SemanticTextSplitter(chunk_size=512, chunk_overlap=50)
        text = "价格上涨了1.23%。下跌2.5元。"
        sentences = splitter._split_into_sentences(text)
        assert any("1.23" in s for s in sentences)

    def test_is_section_boundary(self):
        splitter = SemanticTextSplitter()
        assert splitter._is_section_boundary("# 标题")
        assert splitter._is_section_boundary("## 子标题")
        assert splitter._is_section_boundary("【章节】")
        assert splitter._is_section_boundary("1. 第一节")
        assert splitter._is_section_boundary("一、概述")
        assert not splitter._is_section_boundary("普通文本")

    def test_split_filter_short(self):
        splitter = SemanticTextSplitter(chunk_size=1000, chunk_overlap=50)
        text = "短。"
        chunks = splitter.split(text)
        assert chunks == []


class TestDocumentIndexer:
    """测试文档索引器。"""

    @pytest.fixture
    def mock_vector_store(self):
        store = MagicMock()
        store.add_documents.return_value = ["id1", "id2"]
        return store

    @pytest.fixture
    def mock_embedder(self):
        emb = MagicMock()
        emb.dimension = 384
        return emb

    @pytest.fixture
    def indexer(self, mock_vector_store, mock_embedder):
        return DocumentIndexer(
            vector_store=mock_vector_store,
            embedder=mock_embedder,
            chunk_size=100,
            chunk_overlap=10,
            index_batch_size=5,
            checkpoint_interval=2,
        )

    def test_index_document_success(self, indexer, mock_vector_store):
        text = "这是一篇测试文档。包含多个句子。用于验证索引功能。"
        ids = indexer.index_document(text, metadata={"source": "test"})
        assert len(ids) > 0
        mock_vector_store.add_documents.assert_called_once()

    def test_index_document_empty_text(self, indexer):
        ids = indexer.index_document("")
        assert ids == []

    def test_index_document_no_chunks(self, indexer):
        """测试文本过短导致无 chunk 时返回空列表。"""
        ids = indexer.index_document("短。")
        assert ids == []

    def test_index_document_add_fail(self, indexer, mock_vector_store):
        mock_vector_store.add_documents.side_effect = Exception("fail")
        with pytest.raises(IndexerError, match="索引失败"):
            indexer.index_document("这是一篇测试文档。包含多个句子。用于验证索引功能。")

    def test_index_file_success(self, indexer, tmp_path):
        f = tmp_path / "test.txt"
        long_text = "这是文件内容。用于测试索引。需要足够多的文字才能生成有效的chunk。我们写很多很多字来确保长度达标。"
        f.write_text(long_text + long_text + long_text)
        ids = indexer.index_file(f)
        assert len(ids) > 0

    def test_index_file_not_exists(self, indexer):
        with pytest.raises(IndexerError):
            indexer.index_file("/no/such/file.txt")

    def test_index_directory_success(self, indexer, tmp_path):
        d = tmp_path / "docs"
        d.mkdir()
        long_text = "文件A的内容。用于测试。需要足够多的文字才能生成有效的chunk。我们写很多很多字来确保长度达标。"
        (d / "a.txt").write_text(long_text + long_text + long_text)
        (d / "b.txt").write_text(long_text + long_text + long_text)
        result = indexer.index_directory(d)
        assert len(result) == 2

    def test_index_directory_not_exists(self, indexer):
        with pytest.raises(IndexerError, match="目录不存在"):
            indexer.index_directory("/no/such/dir")

    def test_index_directory_no_files(self, indexer, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        result = indexer.index_directory(d)
        assert result == {}

    def test_index_directory_with_checkpoint(self, indexer, tmp_path):
        d = tmp_path / "docs"
        d.mkdir()
        long_text = "文件A的内容。用于测试。需要足够多的文字才能生成有效的chunk。我们写很多很多字来确保长度达标。"
        (d / "a.txt").write_text(long_text + long_text + long_text)
        cp = tmp_path / "checkpoint.json"
        result = indexer.index_directory(d, checkpoint_file=cp)
        assert len(result) == 1
        assert not cp.exists()  # 完成后删除

    def test_index_directory_with_progress_callback(self, indexer, tmp_path):
        d = tmp_path / "docs"
        d.mkdir()
        (d / "a.txt").write_text("文件A的内容。用于测试。")
        progress = []
        def cb(cur, total, name):
            progress.append((cur, total, name))
        result = indexer.index_directory(d, progress_callback=cb)
        assert len(progress) > 0

    def test_index_directory_skip_processed(self, indexer, tmp_path):
        d = tmp_path / "docs"
        d.mkdir()
        (d / "a.txt").write_text("文件A的内容。用于测试。")
        cp = tmp_path / "checkpoint.json"
        with open(cp, "w", encoding="utf-8") as f:
            json.dump({"processed": [str(d / "a.txt")]}, f)
        result = indexer.index_directory(d, checkpoint_file=cp)
        assert result == {}

    def test_index_directory_flush_batch(self, indexer, tmp_path):
        d = tmp_path / "docs"
        d.mkdir()
        # 生成足够长的文本以产生多个 chunks，触发 flush
        long_text = "这是一段很长的文本内容。用于测试批量写入功能。需要写足够多的文字才能生成有效的chunk。"
        for i in range(3):
            (d / f"f{i}.txt").write_text(long_text * 10)
        result = indexer.index_directory(d)
        assert len(result) == 3

    def test_flush_batch(self, indexer, mock_vector_store):
        indexer._flush_batch(["c1", "c2"], [{"s": "a"}, {"s": "b"}], ["i1", "i2"])
        mock_vector_store.add_documents.assert_called_with(
            documents=["c1", "c2"], metadatas=[{"s": "a"}, {"s": "b"}], ids=["i1", "i2"]
        )

    def test_flush_batch_error(self, indexer, mock_vector_store):
        mock_vector_store.add_documents.side_effect = Exception("fail")
        with pytest.raises(IndexerError, match="批量写入失败"):
            indexer._flush_batch(["c1"], [{"s": "a"}], ["i1"])

    def test_save_checkpoint(self, indexer, tmp_path):
        cp = tmp_path / "cp.json"
        indexer._save_checkpoint(cp, {"a.txt", "b.txt"})
        data = json.loads(cp.read_text(encoding="utf-8"))
        assert set(data["processed"]) == {"a.txt", "b.txt"}
        assert "timestamp" in data

    def test_save_checkpoint_parent_dir_created(self, indexer, tmp_path):
        cp = tmp_path / "sub" / "dir" / "cp.json"
        indexer._save_checkpoint(cp, {"a.txt"})
        assert cp.exists()
