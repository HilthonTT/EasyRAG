from __future__ import annotations

from typing import Any

from easyrag.schema import Chunk, Document
from easyrag.splitters.base import BaseSplitter

# Metadata keys a child chunk carries; `ParentDocumentRetriever` reads them.
PARENT_ID = "parent_id"
PARENT_INDEX = "parent_index"
PARENT_CONTENT = "parent_content"


class ParentChildSplitter(BaseSplitter):
    """Small-to-big chunking: split each document into large parent chunks, and each parent
    into small child chunks.

    Only the children are embedded and searched (small chunks match a question precisely), but
    each child carries its parent's id and text, and `ParentDocumentRetriever` hands the parent to
    the generator (large chunks give it enough context). Set `splitter.parent_chunk_size` to use
    it from config.

    A Markdown parent's heading line is repeated at the top of each of its children.
    """

    def __init__(self, parent: BaseSplitter, child: BaseSplitter) -> None:
        if parent.chunk_size <= child.chunk_size:
            raise ValueError(
                f"The parent chunk size ({parent.chunk_size}) must be larger than the child "
                f"chunk size ({child.chunk_size})"
            )
        super().__init__(child.chunk_size, child.chunk_overlap, child.length)
        self.parent = parent
        self.child = child

    def split_text(self, text: str) -> list[str]:
        return [c.content for c in self.split_documents([Document(content=text)])]

    def split_document(self, document: Document) -> list[tuple[str, dict[str, Any]]]:
        return [(c.content, c.metadata) for c in self.split_documents([document])]

    def split_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            index = 0
            for parent in self.parent.split_documents([doc]):
                section = str(parent.metadata.get("section", ""))
                prefix = f"{section}\n\n" if section and parent.content.startswith(section) else ""
                body = parent.content[len(prefix) :]
                # Split the parent's text as if it were the document, keeping its metadata
                # (language, so code still splits at definitions; and the section).
                child_doc = Document(content=body, metadata=parent.metadata, id=doc.id)
                for piece, extra in self.child.split_document(child_doc):
                    if prefix and not piece.startswith(prefix):
                        piece = prefix + piece
                    metadata = {
                        **parent.metadata,
                        **extra,
                        "chunk_index": index,
                        PARENT_ID: parent.id,
                        PARENT_INDEX: parent.metadata["chunk_index"],
                        PARENT_CONTENT: parent.content,
                    }
                    chunks.append(Chunk(content=piece, document_id=doc.id, metadata=metadata))
                    index += 1
        return chunks
