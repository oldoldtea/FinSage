"""文档分块与索引构建模块。

实现语义切分策略，将金融文档分割为适合向量检索的文本块。
"""

import re
from pathlib import Path
from typing import Any

from config import settings
from knowledge.embedder import BaseEmbedder, EmbedderFactory
from knowledge.vector_store import VectorStore
from utils.logger import get_logger

logger = get_logger()


class IndexerError(Exception):
    """索引器异常。"""

    pass


class SemanticTextSplitter:
    """语义文本切分器。

    采用语义切分策略，保持金融术语和句子完整性。
    """

    # 金融文档常见的章节标题模式
    _SECTION_PATTERNS = [
        r"^#{1,6}\s+",  # Markdown 标题
        r"^【[^】]+】",  # 中文方括号标题
        r"^\d+[\.、]\s*",  # 数字序号
        r"^[一二三四五六七八九十]+[、．]\s*",  # 中文数字序号
        r"^（[一二三四五六七八九十]+）",  # 中文括号序号
    ]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> None:
        """初始化切分器。

        Args:
            chunk_size: 每个文本块的目标字符数。
            chunk_overlap: 相邻块之间的重叠字符数。
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _is_section_boundary(self, line: str) -> bool:
        """判断是否为章节边界。

        Args:
            line: 文本行。

        Returns:
            是否为章节标题行。
        """
        stripped = line.strip()
        for pattern in self._SECTION_PATTERNS:
            if re.match(pattern, stripped):
                return True
        return False

    def _split_into_sentences(self, text: str) -> list[str]:
        """将文本按句子切分。

        保持金融术语中的小数点不被误切。

        Args:
            text: 原始文本。

        Returns:
            句子列表。
        """
        # 保护常见金融缩写和小数
        protected = text
        # 临时替换小数点
        protected = re.sub(r"(\d)\.(\d)", r"\1<DECIMAL>\2", protected)

        # 按中文/英文句末标点切分
        sentences = re.split(r"(?<=[。！？.;!?])\s+", protected)

        # 恢复小数点
        sentences = [s.replace("<DECIMAL>", ".") for s in sentences]

        return [s.strip() for s in sentences if s.strip()]

    def split(self, text: str) -> list[str]:
        """执行语义切分。

        切分策略：
        1. 优先在章节标题处切分
        2. 其次在句子边界处切分
        3. 保证每个块不超过 chunk_size
        4. 相邻块保留 overlap 重叠

        Args:
            text: 原始长文本。

        Returns:
            文本块列表。
        """
        if not text:
            return []

        lines = text.split("\n")
        chunks = []
        current_chunk = []
        current_size = 0

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 遇到章节标题，先保存当前块
            if self._is_section_boundary(line) and current_chunk:
                chunks.append("\n".join(current_chunk))
                # 保留重叠部分
                overlap_text = "\n".join(current_chunk)[-self.chunk_overlap :]
                current_chunk = [overlap_text, line] if overlap_text else [line]
                current_size = len(line)
                continue

            line_sentences = self._split_into_sentences(line)
            for sentence in line_sentences:
                sentence_len = len(sentence)

                if current_size + sentence_len > self.chunk_size and current_chunk:
                    chunks.append("\n".join(current_chunk))
                    # 保留重叠
                    overlap_text = "\n".join(current_chunk)[-self.chunk_overlap :]
                    current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                    current_size = len(current_chunk[0]) + sentence_len
                else:
                    current_chunk.append(sentence)
                    current_size += sentence_len

        # 保存最后一块
        if current_chunk:
            chunks.append("\n".join(current_chunk))

        # 过滤过短的块
        min_length = self.chunk_size // 4
        chunks = [c for c in chunks if len(c.strip()) >= min_length]

        logger.info(f"文本切分完成: {len(text)} 字符 -> {len(chunks)} 个块")
        return chunks


class DocumentIndexer:
    """文档索引器。

    负责将文档分块、向量化并存储到向量数据库。
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedder: BaseEmbedder | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        """初始化索引器。

        Args:
            vector_store: 向量存储实例，为 None 时自动创建。
            embedder: Embedding 模型实例，为 None 时自动创建。
            chunk_size: 切分块大小，默认从配置读取。
            chunk_overlap: 重叠大小，默认从配置读取。
        """
        self.vector_store = vector_store or VectorStore()
        self.embedder = embedder or EmbedderFactory.create()
        self.splitter = SemanticTextSplitter(
            chunk_size=chunk_size or settings.get("knowledge.indexer.chunk_size", 512),
            chunk_overlap=chunk_overlap or settings.get("knowledge.indexer.chunk_overlap", 50),
        )

    def index_document(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[str]:
        """索引单篇文档。

        Args:
            text: 文档全文。
            metadata: 文档元数据。

        Returns:
            生成的文档块 ID 列表。
        """
        if not text:
            logger.warning("文档内容为空，跳过索引")
            return []

        chunks = self.splitter.split(text)
        if not chunks:
            return []

        metadatas = []
        base_metadata = metadata or {}
        for i, chunk in enumerate(chunks):
            chunk_meta = {
                **base_metadata,
                "chunk_index": i,
                "chunk_total": len(chunks),
            }
            metadatas.append(chunk_meta)

        try:
            ids = self.vector_store.add_documents(
                documents=chunks,
                metadatas=metadatas,
            )
            logger.info(f"文档索引完成: {len(chunks)} 个块")
            return ids
        except Exception as e:
            logger.error(f"文档索引失败: {e}")
            raise IndexerError(f"索引失败: {e}")

    def index_file(self, file_path: str | Path, loader: Any | None = None) -> list[str]:
        """从文件加载并索引文档。

        Args:
            file_path: 文件路径。
            loader: 文档加载器实例，为 None 时使用默认加载器。

        Returns:
            文档块 ID 列表。
        """
        from data.loader import DocumentLoader

        if loader is None:
            loader = DocumentLoader()

        try:
            doc = loader.load(file_path)
            metadata = {
                "source": doc.get("source", str(file_path)),
                "format": doc.get("format", "unknown"),
                **doc.get("metadata", {}),
            }
            return self.index_document(doc["text"], metadata=metadata)
        except Exception as e:
            logger.error(f"文件索引失败 {file_path}: {e}")
            raise IndexerError(f"文件索引失败: {e}")

    def index_directory(
        self,
        directory: str | Path,
        pattern: str = "*",
    ) -> dict[str, list[str]]:
        """批量索引目录下的文档。

        Args:
            directory: 目录路径。
            pattern: 文件匹配模式。

        Returns:
            文件名到文档块 ID 列表的映射。
        """
        from data.loader import DocumentLoader

        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            raise IndexerError(f"目录不存在: {dir_path}")

        results = {}
        loader = DocumentLoader()

        for file_path in dir_path.rglob(pattern):
            if not file_path.is_file():
                continue

            # 检查扩展名是否支持
            ext = file_path.suffix.lower()
            if ext not in loader._loaders:
                continue

            try:
                ids = self.index_file(file_path, loader=loader)
                results[str(file_path)] = ids
            except Exception as e:
                logger.warning(f"跳过文件 {file_path}: {e}")
                continue

        logger.info(f"目录索引完成: {len(results)} 个文件")
        return results
