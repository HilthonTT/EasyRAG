from __future__ import annotations

from typing import Any

from easyrag.multimodal import is_element
from easyrag.schema import Chunk, Document
from easyrag.splitters.base import BaseSplitter, element_chunks
from easyrag.splitters.markdown import MarkdownSplitter
from easyrag.splitters.recursive import RecursiveCharacterSplitter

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
            if is_element(doc):  # searched and returned whole: it is its own parent
                chunks.extend(element_chunks(doc, self.chunk_size, self.length))
                continue
            index = 0
            for parent in self.parent.split_documents([doc]):
                section = str(parent.metadata.get("section", ""))
                candidate = f"{section}\n\n"
                prefix = candidate if section and parent.content.startswith(candidate) else ""
                body = parent.content[len(prefix) :]
                # Split the parent's text as if it were the document, keeping its metadata
                # (language, so code still splits at definitions; and the section).
                child_doc = Document(content=body, metadata=parent.metadata, id=doc.id)
                child = self.child
                if isinstance(child, MarkdownSplitter) and isinstance(
                    self.parent, MarkdownSplitter
                ):
                    # The parent already split by heading: don't look for headings again (a
                    # parent cut inside a code fence would turn `# comment` lines into them).
                    child = child._recursive
                for piece, extra in self._with_prefix(child.split_document(child_doc), prefix):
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

    def _with_prefix(
        self, pieces: list[tuple[str, dict[str, Any]]], prefix: str
    ) -> list[tuple[str, dict[str, Any]]]:
        """Put the parent's heading line in front of each child piece, re-splitting a piece
        that would then exceed `child.chunk_size` (the child splitter never saw the heading)."""
        if not prefix:
            return pieces
        size, length = self.child.chunk_size, self.child.length
        # Leave room for the heading, but never squeeze the text below a quarter (as Markdown).
        room = max(size - length(prefix), size // 4, 1)
        resplitter = RecursiveCharacterSplitter(
            room, min(self.child.chunk_overlap, room - 1), length_function=length
        )
        result = []
        for piece, extra in pieces:
            if piece.startswith(prefix):
                result.append((piece, extra))
            elif length(prefix + piece) <= size:
                result.append((prefix + piece, extra))
            else:
                result.extend((prefix + part, extra) for part in resplitter.split_text(piece))
        return result
