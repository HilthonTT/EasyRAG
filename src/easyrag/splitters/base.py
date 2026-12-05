from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from easyrag.multimodal import element_pieces, is_element
from easyrag.schema import Chunk, Document
from easyrag.splitters.length import LengthFunction


class BaseSplitter(ABC):
    """Interface for splitting text into chunks.

    `chunk_size` and `chunk_overlap` are measured with `length_function`: characters (`len`, the
    default) or tokens (see `easyrag.splitters.length`).
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        length_function: LengthFunction | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length: LengthFunction = length_function or len

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split one string into pieces of at most roughly `chunk_size`."""

    def split_document(self, document: Document) -> list[tuple[str, dict[str, Any]]]:
        """The pieces of one document, each with metadata to add to its chunk (e.g. the
        section a Markdown splitter found). Override to use the document's metadata."""
        return [(piece, {}) for piece in self.split_text(document.content)]

    def split_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            if is_element(doc):  # a table, equation or image is never cut mid-way
                chunks.extend(element_chunks(doc, self.chunk_size, self.length))
                continue
            for i, (piece, extra) in enumerate(self.split_document(doc)):
                metadata = {**doc.metadata, **extra, "chunk_index": i}
                chunks.append(Chunk(content=piece, document_id=doc.id, metadata=metadata))
        return chunks


def element_chunks(document: Document, chunk_size: int, length: LengthFunction) -> list[Chunk]:
    """The chunks of a table, equation or image document (see `easyrag.multimodal`)."""
    return [
        Chunk(
            content=piece, document_id=document.id, metadata={**document.metadata, "chunk_index": i}
        )
        for i, piece in enumerate(element_pieces(document, chunk_size, length))
    ]
