"""文档分块与索引构建模块。

实现语义切分策略，将金融文档分割为适合向量检索的文本块。
优化特性：
- 批量索引（收集所有 chunks 后统一批量写入）
- 进度跟踪和内存控制
- 断点续传（记录已处理文件）
- 流式处理大目录
"""

import json
import re
from pathlib import Path
from typing import Any, Callable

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
    支持批量索引、进度跟踪和断点续传。
    """

    # 默认批量收集大小（多少个 chunks 后统一写入）
    DEFAULT_INDEX_BATCH_SIZE = 2000
    # 默认进度保存间隔（处理多少个文件后保存进度）
    DEFAULT_CHECKPOINT_INTERVAL = 10

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedder: BaseEmbedder | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        index_batch_size: int = DEFAULT_INDEX_BATCH_SIZE,
        checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL,
    ) -> None:
        """初始化索引器。

        Args:
            vector_store: 向量存储实例，为 None 时自动创建。
            embedder: Embedding 模型实例，为 None 时自动创建。
            chunk_size: 切分块大小，默认从配置读取。
            chunk_overlap: 重叠大小，默认从配置读取。
            index_batch_size: 批量索引的 chunk 数量阈值。
            checkpoint_interval: 进度保存间隔（文件数）。
        """
        self.vector_store = vector_store or VectorStore()
        self.embedder = embedder or EmbedderFactory.create()
        self.splitter = SemanticTextSplitter(
            chunk_size=chunk_size or settings.get("knowledge.indexer.chunk_size", 512),
            chunk_overlap=chunk_overlap or settings.get("knowledge.indexer.chunk_overlap", 50),
        )
        self.index_batch_size = index_batch_size
        self.checkpoint_interval = checkpoint_interval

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
        progress_callback: Callable[[int, int, str], None] | None = None,
        checkpoint_file: str | Path | None = None,
    ) -> dict[str, list[str]]:
        """批量索引目录下的文档（优化版）。

        特性：
        - 收集所有 chunks 后统一批量写入（而非逐文件写入）
        - 支持进度回调
        - 支持断点续传（通过 checkpoint_file）
        - 内存控制（限制同时加载的文档数）

        Args:
            directory: 目录路径。
            pattern: 文件匹配模式。
            progress_callback: 进度回调函数，参数为 (当前数, 总数, 当前文件)。
            checkpoint_file: 断点续传文件路径，为 None 时不启用。

        Returns:
            文件名到文档块 ID 列表的映射。
        """
        from data.loader import DocumentLoader

        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            raise IndexerError(f"目录不存在: {dir_path}")

        loader = DocumentLoader()

        # 收集所有待处理文件
        all_files = []
        for file_path in dir_path.rglob(pattern):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext not in loader._loaders:
                continue
            all_files.append(file_path)

        total_files = len(all_files)
        if total_files == 0:
            logger.warning(f"目录中无匹配文件: {dir_path}")
            return {}

        # 加载断点
        processed_files: set[str] = set()
        if checkpoint_file and Path(checkpoint_file).exists():
            try:
                with open(checkpoint_file, "r", encoding="utf-8") as f:
                    checkpoint_data = json.load(f)
                processed_files = set(checkpoint_data.get("processed", []))
                logger.info(f"加载断点: 已处理 {len(processed_files)}/{total_files} 个文件")
            except Exception as e:
                logger.warning(f"加载断点失败: {e}")

        # 批量收集 chunks
        all_chunks: list[str] = []
        all_metadatas: list[dict[str, Any]] = []
        all_ids: list[str] = []
        file_to_ids: dict[str, list[str]] = {}
        files_since_checkpoint = 0

        for idx, file_path in enumerate(all_files, 1):
            file_str = str(file_path)

            # 跳过已处理文件
            if file_str in processed_files:
                logger.debug(f"跳过已处理文件: {file_path.name}")
                if progress_callback:
                    progress_callback(idx, total_files, file_path.name)
                continue

            if progress_callback:
                progress_callback(idx, total_files, file_path.name)

            try:
                doc = loader.load(file_path)
                text = doc["text"]
                if not text:
                    continue

                chunks = self.splitter.split(text)
                if not chunks:
                    continue

                base_metadata = {
                    "source": doc.get("source", file_str),
                    "format": doc.get("format", "unknown"),
                    **doc.get("metadata", {}),
                }

                file_ids: list[str] = []
                for i, chunk in enumerate(chunks):
                    chunk_meta = {
                        **base_metadata,
                        "chunk_index": i,
                        "chunk_total": len(chunks),
                    }
                    all_chunks.append(chunk)
                    all_metadatas.append(chunk_meta)
                    # 预生成 ID
                    chunk_id = f"{file_path.stem}_{i}_{hash(chunk) & 0xFFFFFFFF:08x}"
                    all_ids.append(chunk_id)
                    file_ids.append(chunk_id)

                file_to_ids[file_str] = file_ids
                processed_files.add(file_str)
                files_since_checkpoint += 1

                # 达到批量阈值时写入
                if len(all_chunks) >= self.index_batch_size:
                    self._flush_batch(all_chunks, all_metadatas, all_ids)
                    all_chunks = []
                    all_metadatas = []
                    all_ids = []

                # 保存断点
                if checkpoint_file and files_since_checkpoint >= self.checkpoint_interval:
                    self._save_checkpoint(checkpoint_file, processed_files)
                    files_since_checkpoint = 0

            except Exception as e:
                logger.warning(f"跳过文件 {file_path}: {e}")
                continue

        # 写入剩余 chunks
        if all_chunks:
            self._flush_batch(all_chunks, all_metadatas, all_ids)

        # 保存最终断点
        if checkpoint_file:
            self._save_checkpoint(checkpoint_file, processed_files)
            # 全部完成后删除断点文件
            if len(processed_files) >= total_files:
                try:
                    Path(checkpoint_file).unlink()
                    logger.info("所有文件处理完成，断点文件已删除")
                except Exception:
                    pass

        logger.info(f"目录索引完成: {len(file_to_ids)}/{total_files} 个文件")
        return file_to_ids

    def _flush_batch(
        self,
        chunks: list[str],
        metadatas: list[dict[str, Any]],
        ids: list[str],
    ) -> None:
        """批量写入 chunks 到向量库。

        Args:
            chunks: 文本块列表。
            metadatas: 元数据列表。
            ids: ID 列表。
        """
        try:
            self.vector_store.add_documents(
                documents=chunks,
                metadatas=metadatas,
                ids=ids,
            )
            logger.info(f"批量写入: {len(chunks)} 个 chunks")
        except Exception as e:
            logger.error(f"批量写入失败: {e}")
            raise IndexerError(f"批量写入失败: {e}")

    @staticmethod
    def _save_checkpoint(checkpoint_file: str | Path, processed_files: set[str]) -> None:
        """保存断点信息。

        Args:
            checkpoint_file: 断点文件路径。
            processed_files: 已处理文件集合。
        """
        try:
            checkpoint_path = Path(checkpoint_file)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "processed": sorted(processed_files),
                        "timestamp": __import__("time").time(),
                    },
                    f,
                    ensure_ascii=False,
                )
        except Exception as e:
            logger.warning(f"保存断点失败: {e}")
