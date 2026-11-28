from __future__ import annotations

from collections.abc import Collection

from easyrag.filters import MetadataFilter, compile_filter
from easyrag.retrievers.base import BaseRetriever
from easyrag.schema import Chunk, RetrievedChunk
from easyrag.splitters.parent import PARENT_CONTENT, PARENT_ID, PARENT_INDEX


class ParentDocumentRetriever(BaseRetriever):
    """Search small child chunks, return their large parent chunks (see `ParentChildSplitter`).

    Children of the same parent count once, at the rank of the best one. Chunks without a parent
    (indexed by another splitter) are returned as they are. A parent keeps its children's
    metadata (source, page, section), and its id is the parent's id, so it is de-duplicated
    across queries and pipelines like any chunk.
    """

    def __init__(self, retriever: BaseRetriever, top_k: int = 4, children_per_parent: int = 4):
        super().__init__(top_k)
        self.retriever = retriever
        self.children_per_parent = max(1, children_per_parent)

    def leaves(self) -> list[BaseRetriever]:
        return self.retriever.leaves()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.retriever.add_chunks(chunks)

    def remove_chunks(self, chunk_ids: Collection[str]) -> None:
        self.retriever.remove_chunks(chunk_ids)

    def retrieve(
        self, query: str, top_k: int | None = None, filter: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.top_k
        predicate = compile_filter(filter)
        k = top_k * self.children_per_parent
        while True:
            if predicate is None:  # a custom retriever may predate the filter argument
                children = self.retriever.retrieve(query, k)
            else:
                children = self.retriever.retrieve(query, k, filter=predicate)
            parents = collapse_to_parents(children)
            # Fewer parents than wanted, but more children exist: look deeper (at most twice).
            if (
                len(parents) >= top_k
                or len(children) < k
                or k >= top_k * self.children_per_parent * 4
            ):
                return parents[:top_k]
            k *= 2


def collapse_to_parents(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Replace each child by its parent, keeping the first (best) occurrence of each parent."""
    parents: list[RetrievedChunk] = []
    seen: set[str] = set()
    for result in results:
        chunk = result.chunk
        parent_id = chunk.metadata.get(PARENT_ID)
        content = chunk.metadata.get(PARENT_CONTENT)
        if not isinstance(parent_id, str) or not isinstance(content, str):
            if chunk.id not in seen:
                seen.add(chunk.id)
                parents.append(result)
            continue
        if parent_id in seen:
            continue
        seen.add(parent_id)
        metadata = {
            k: v
            for k, v in chunk.metadata.items()
            if k not in (PARENT_ID, PARENT_CONTENT, PARENT_INDEX, "chunk_index")
        }
        metadata["chunk_index"] = chunk.metadata.get(
            PARENT_INDEX, chunk.metadata.get("chunk_index")
        )
        parent = Chunk(
            content=content, document_id=chunk.document_id, metadata=metadata, id=parent_id
        )
        parents.append(RetrievedChunk(parent, result.score))
    return parents
